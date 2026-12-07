"""Report figure: the effect of each Pan-Tompkins stage on real ECG.

Run: python analysis/plot_pan_tompkins_stages.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
from app.processing import hrv  # noqa: E402

FS_HZ = 250.0                       # Pico ECG sampling rate [L-HRV]
DEFAULT_SESSION = "20261127T154531Z_quiet_s10"
CONTEXT_S = 30.0                    # segment given to pan_tompkins (learning phase + steady state)
QUALITY_WIN_S = 10.0                # the window length the live quality gate uses
OUT = REPO_ROOT / "analysis" / "results" / "pan_tompkins_stages"

INK, GREY, RED, BLUE = "#111111", "#7a7a7a", "#c8102e", "#0072b2"


def stages(x: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """Intermediate signals, computed exactly as in hrv.pan_tompkins (same order and constants)."""
    bp = hrv.bandpass_qrs(x, fs)
    der = np.convolve(bp, np.array([1, 2, 0, -2, -1]) * fs / 8.0, mode="same")   # 5-point derivative [PT85]
    sq = der ** 2                                                               # squaring [PT85]
    w = max(1, int(round(hrv.PT_INTEGRATION_S * fs)))
    mwi = np.convolve(sq, np.ones(w) / w, mode="same")                          # 150 ms integration [PT85]
    return {"bp": bp, "der": der, "sq": sq, "mwi": mwi, "w": w}


def pick_window(t_ms: np.ndarray, x: np.ndarray, a_ms: int, b_ms: int, fs: float) -> int:
    """Start index of the first 10 s window in [a, b) (after the context's learning time)
    that passes hrv.ecg_quality, so the figure shows a typical clean stretch, not a hand-picked one."""
    n_win = int(QUALITY_WIN_S * fs)
    i0 = int(np.searchsorted(t_ms, a_ms + 1000 * hrv.PT_LEARN_S * 2))
    i_end = int(np.searchsorted(t_ms, b_ms))
    for i in range(i0, i_end - n_win, n_win // 2):
        if hrv.ecg_quality(x[i:i + n_win], fs)["ok"]:
            return i
    raise SystemExit("no 10 s window in this phase passes the ECG quality gate")


def norm(y: np.ndarray) -> np.ndarray:
    m = np.max(np.abs(y))
    return y / m if m > 0 else y


def main() -> None:
    ap = argparse.ArgumentParser(description="Pan-Tompkins stage-by-stage figure from a real session")
    ap.add_argument("--session", default=DEFAULT_SESSION)
    ap.add_argument("--phase", default="baseline")
    ap.add_argument("--seconds", type=float, default=6.0, help="length of the shown excerpt")
    args = ap.parse_args()

    sd = L.SESSIONS_DIR / args.session
    if not (sd / "ecg.csv").exists():
        raise SystemExit(f"{sd}/ecg.csv not found (raw data is local only, data/raw is gitignored)")
    spans = L.phase_spans(L.read_rows(sd / "events.csv"))
    if args.phase not in spans:
        raise SystemExit(f"phase {args.phase!r} not in {sorted(spans)}")
    t_ms, x = L.load_signal(sd / "ecg.csv")
    a_ms, b_ms = spans[args.phase]

    i_show = pick_window(t_ms, x, a_ms, b_ms, FS_HZ)
    # Context: the shown window sits inside a 30 s segment that starts >= 2 learning phases
    # earlier, so threshold initialisation is finished before the excerpt begins.
    c0 = max(0, i_show - int((CONTEXT_S - QUALITY_WIN_S) * FS_HZ))
    c1 = min(len(x), c0 + int(CONTEXT_S * FS_HZ))
    seg_t, seg = t_ms[c0:c1], x[c0:c1]
    if np.any(np.diff(seg_t) > 2 * 1000 / FS_HZ):
        raise SystemExit("context segment has a gap; pick another phase/session")

    S = stages(seg, FS_HZ)
    r_idx = hrv.pan_tompkins(seg, FS_HZ)                             # the real detector output
    cands, _ = find_peaks(S["mwi"], distance=int(hrv.PT_REFRACTORY_S * FS_HZ))
    # An integrator peak counts as "accepted" if a final R peak lies within half the window of it
    # (pan_tompkins relocates each accepted integrator peak to the R wave nearby).
    half = S["w"] // 2 + 1
    acc = np.array([any(abs(c - r) <= half for r in r_idx) for c in cands], dtype=bool)

    s0 = i_show - c0
    s1 = s0 + int(args.seconds * FS_HZ)
    tt = (np.arange(s1 - s0)) / FS_HZ
    sl = slice(s0, s1)
    in_view = lambda idx: idx[(idx >= s0) & (idx < s1)]  # noqa: E731

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    # 3.5 in = IEEE single column width (general knowledge: IEEE templates); tall stacked layout
    fig, ax = plt.subplots(6, 1, figsize=(3.5, 6.4), sharex=True)
    lw = 0.8

    ax[0].plot(tt, seg[sl], color=INK, lw=lw)
    ax[0].set(title="(a) Raw ECG (AD8232, 250 Hz)", ylabel="ADC counts")

    ax[1].plot(tt, norm(S["bp"][sl]), color=INK, lw=lw)
    ax[1].set(title="(b) Band-pass filter, 5–15 Hz")

    ax[2].plot(tt, norm(S["der"][sl]), color=INK, lw=lw)
    ax[2].set(title="(c) Five-point derivative")

    ax[3].plot(tt, norm(S["sq"][sl]), color=INK, lw=lw)
    ax[3].set(title="(d) Squaring")

    m = S["mwi"][sl]
    mmax = np.max(m)
    ax[4].plot(tt, m / mmax, color=INK, lw=lw)
    ci = in_view(cands)
    a_ok = ci[acc[np.isin(cands, ci)]]
    a_no = ci[~acc[np.isin(cands, ci)]]
    ax[4].plot((a_ok - s0) / FS_HZ, S["mwi"][a_ok] / mmax, "o", ms=4, mfc=RED, mec=RED,
               label="QRS (accepted)")
    ax[4].plot((a_no - s0) / FS_HZ, S["mwi"][a_no] / mmax, "x", ms=4, color=BLUE, mew=1.1,
               label="Noise peak (rejected)")
    ax[4].set(title=f"(e) Moving-window integration, {int(hrv.PT_INTEGRATION_S * 1000)} ms", ylim=(-0.05, 1.12))

    ri = in_view(r_idx)
    ax[5].plot(tt, seg[sl], color=INK, lw=lw)
    lo, hi = np.min(seg[sl]), np.max(seg[sl])
    # marker drawn just above each R peak so the peak itself stays visible
    ax[5].plot((ri - s0) / FS_HZ, seg[ri] + 0.14 * (hi - lo), "v", ms=4.5, color=RED, label="R peak")
    ax[5].set(title="(f) Raw ECG with detected R peaks", ylabel="ADC counts", xlabel="Time (s)")
    ax[5].set_ylim(lo - 0.05 * (hi - lo), hi + 0.26 * (hi - lo))

    for k in (1, 2, 3, 4):
        ax[k].set_ylabel("Normalised")
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
        a.set_xlim(0, args.seconds)

    rr = np.diff(ri) * 1000 / FS_HZ
    hr = f"{60000 / np.mean(rr):.0f} bpm" if rr.size else "n/a"
    handles = ax[4].get_legend_handles_labels()[0] + ax[5].get_legend_handles_labels()[0]
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", bbox_to_anchor=(0.5, 0.045),
               ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.text(0.5, 0.004, f"Real recording, {args.phase} phase (seated rest): {len(ri)} beats in {args.seconds:g} s,\n"
             f"mean HR {hr}. (b)-(e) scaled to their maximum in the excerpt.",
             ha="center", fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"Saved {OUT.relative_to(REPO_ROOT)}.pdf and .png  (session {args.session}, phase {args.phase}, "
          f"excerpt starts {(t_ms[i_show] - a_ms) / 1000:.1f} s into the phase; {len(ri)} R peaks shown, "
          f"{int((~acc[np.isin(cands, ci)]).sum())} noise peaks)")


if __name__ == "__main__":
    main()
