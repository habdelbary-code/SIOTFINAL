"""Make synthetic noise-augmented copies of real sessions (NSTDB noise on ECG, simulated artefacts on GSR) for the robustness test.

Run: python analysis/make_noisy_sessions.py
Data: MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984), https://physionet.org/content/nstdb/1.0.0/, ODC-By 1.0.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import nstdb  # noqa: E402
from app.processing import hrv  # noqa: E402

SESSIONS_DIR = REPO_ROOT / "data" / "raw" / "sessions"
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"

SNR_LEVELS_DB = (24, 18, 12, 6, 0)   # NSTDB-style ladder [NSTDB]
BASE_SEED = 20261117                 # seed = BASE_SEED + session index (recorded in meta)
NSTDB_WEIGHTS = {"bw": 0.5, "em": 1.0, "ma": 1.0}  # wander is easier for PT's 5 Hz high-pass
ADC_MAX = 65535
LEADOFF_EVENTS, LEADOFF_DUR_S = 3, (2.0, 20.0)
ECG_MID_COUNTS = 33300               # mid-scale level seen in the archived noise-only session
GSR_SPIKES_PER_MIN, GSR_SPIKE_DUR_S = 1.0, (0.2, 2.0)
GSR_CONTACT_EVENTS, GSR_CONTACT_DUR_S, GSR_CONTACT_SD = 2, (2.0, 20.0), 3.0


def gsr_severity(snr_db: float) -> float:
    """GSR artefact scale (session SDs): x2 per 6 dB, 1.0 at 12 dB."""
    return 2.0 ** ((24 - snr_db) / 6) / 4


def qrs_signal_power(x: np.ndarray, fs: float) -> tuple[float, float]:
    """NSTDB-style S = A^2 / 8 with A = median QRS peak-to-peak (ADC counts)."""
    peaks = hrv.pan_tompkins(x, fs)
    half = int(0.05 * fs)  # +/-50 ms around each R peak spans the QRS
    pp = [np.ptp(x[max(0, p - half): p + half + 1]) for p in peaks]
    a = float(np.median(pp))
    return a * a / 8.0, a


def unit_nstdb_noise(n: int, fs: float, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Weighted bw+em+ma mix at fs, n samples, unit RMS."""
    total, used = np.zeros(n), {}
    for rec, w in NSTDB_WEIGHTS.items():
        mv, fs_n = nstdb.load(rec)
        ch = int(rng.integers(mv.shape[1]))
        ratio = Fraction(int(fs), int(fs_n))
        x = resample_poly(mv[:, ch], ratio.numerator, ratio.denominator)
        if len(x) < n:
            raise ValueError(f"NSTDB {rec} shorter than session ({len(x)} < {n} samples)")
        start = int(rng.integers(0, len(x) - n + 1))
        seg = x[start:start + n] - x[start:start + n].mean()
        total += w * seg / np.sqrt(np.mean(seg ** 2))
        used[rec] = {"channel": ch, "start_sample_at_fs": start, "weight": w}
    return total / np.sqrt(np.mean(total ** 2)), used


def scale_to_snr(unit_noise: np.ndarray, signal_power: float, snr_db: float) -> np.ndarray:
    return unit_noise * np.sqrt(signal_power / 10 ** (snr_db / 10))


def add_leadoffs(y: np.ndarray, t: np.ndarray, fs: float, rng: np.random.Generator) -> list[dict]:
    """In place: replace random stretches with disconnect patterns."""
    arts = []
    for _ in range(LEADOFF_EVENTS):
        n = int(rng.uniform(*LEADOFF_DUR_S) * fs)
        s = int(rng.integers(0, len(y) - n))
        kind = str(rng.choice(["rail_switching", "flat_near_zero", "noise_only"]))
        if kind == "rail_switching":
            seq, level = [], float(rng.choice([0, ADC_MAX]))
            while len(seq) < n:  # dwell ~100 ms at each rail, as seen in archived s01
                seq += [level] * max(1, int(rng.exponential(0.1 * fs)))
                level = ADC_MAX - level
            y[s:s + n] = seq[:n]
        elif kind == "flat_near_zero":
            y[s:s + n] = rng.choice(np.arange(128, 225, 16), n)  # quantised ~130-220 counts
        else:
            y[s:s + n] = ECG_MID_COUNTS + 150 * rng.standard_normal(n)
        arts.append({"stream": "ecg", "type": f"leadoff_{kind}",
                     "start_utc_ms": int(t[s]), "end_utc_ms": int(t[s + n - 1])})
    return arts


def gsr_artefacts(x: np.ndarray, t: np.ndarray, fs: float, sev: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    sd = float(x.std())
    y = x.astype(float) + rng.choice([-1, 1]) * sev * sd * np.linspace(0, 1, len(x))  # drift
    arts = [{"stream": "gsr", "type": "drift", "start_utc_ms": int(t[0]), "end_utc_ms": int(t[-1])}]
    for _ in range(rng.poisson(GSR_SPIKES_PER_MIN * len(x) / fs / 60)):
        n = max(2, int(rng.uniform(*GSR_SPIKE_DUR_S) * fs))
        s = int(rng.integers(0, len(y) - n))
        amp = rng.choice([-1, 1]) * sev * sd * rng.uniform(1, 3)
        y[s:s + n] += amp * np.sin(np.linspace(0, np.pi, n))
        arts.append({"stream": "gsr", "type": "movement",
                     "start_utc_ms": int(t[s]), "end_utc_ms": int(t[s + n - 1])})
    for _ in range(GSR_CONTACT_EVENTS):
        n = int(rng.uniform(*GSR_CONTACT_DUR_S) * fs)
        s = int(rng.integers(0, len(y) - n))
        y[s:s + n] = y[s] + rng.choice([-1, 1]) * GSR_CONTACT_SD * sd
        arts.append({"stream": "gsr", "type": "contact_loss",
                     "start_utc_ms": int(t[s]), "end_utc_ms": int(t[s + n - 1])})
    return y, arts


def read_signal(path: Path) -> tuple[list[str], list[list[str]], np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header, rows = next(r), list(r)
    t = np.array([int(row[0]) for row in rows], dtype=np.int64)
    x = np.array([float(row[2]) for row in rows])
    return header, rows, t, x


def write_signal(path: Path, header, rows, values: np.ndarray) -> None:
    v = np.clip(np.round(values), 0, ADC_MAX).astype(int)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([row[0], row[1], int(val), row[3]] for row, val in zip(rows, v))


def main() -> None:
    nstdb.fetch()  # no-op if already downloaded
    sources = sorted(p for p in SESSIONS_DIR.iterdir() if (p / "meta.json").exists()
                     and not json.loads((p / "meta.json").read_text()).get("synthetic"))
    for k, sd in enumerate(sources):
        snr = SNR_LEVELS_DB[k % len(SNR_LEVELS_DB)]
        seed = BASE_SEED + k
        out = SYNTH_DIR / f"{sd.name}_noisy_{snr:02d}dB"
        if out.exists():
            print(f"{out.name}: exists, skipped (never overwritten)")
            continue
        rng = np.random.default_rng(seed)

        # --- ECG ---
        e_head, e_rows, t_e, x_e = read_signal(sd / "ecg.csv")
        fs_e = 1000.0 / float(np.median(np.diff(t_e)))
        S, qrs_pp = qrs_signal_power(x_e, fs_e)
        unit, used = unit_nstdb_noise(len(x_e), fs_e, rng)
        noise = scale_to_snr(unit, S, snr)
        achieved = 10 * np.log10(S / np.mean(noise ** 2))
        y_e = x_e + noise
        # Mains hum and lead disconnects removed: NSTDB noise only.
        # Their random draws are still made and discarded so every later draw (the GSR
        # artefacts) is identical to the earlier run; only the removal changes the results.
        rng.uniform(0, 2 * np.pi)                     # was: mains phase
        add_leadoffs(y_e.copy(), t_e, fs_e, rng)       # was: lead disconnects (output discarded)
        arts = []

        # --- GSR ---
        g_head, g_rows, t_g, x_g = read_signal(sd / "gsr.csv")
        fs_g = 1000.0 / float(np.median(np.diff(t_g)))
        y_g, g_arts = gsr_artefacts(x_g, t_g, fs_g, gsr_severity(snr), rng)
        arts += g_arts

        # --- write ---
        out.mkdir(parents=True, exist_ok=False)
        write_signal(out / "ecg.csv", e_head, e_rows, y_e)
        write_signal(out / "gsr.csv", g_head, g_rows, y_g)
        for f in ("events.csv", "tlx.csv"):
            shutil.copy2(sd / f, out / f)
        with open(out / "artefacts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["stream", "type", "start_utc_ms", "end_utc_ms"])
            w.writeheader()
            w.writerows(arts)
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        meta.update({
            "session_id": out.name,
            "synthetic": True,
            "synthetic_from": sd.name,
            "synthetic_purpose": "noise robustness test only -- not collected data, not for model fitting",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "script": "analysis/make_noisy_sessions.py",
            "seed": seed,
            "noise": {
                "ecg_target_snr_db": snr, "ecg_achieved_snr_db": round(float(achieved), 2),
                "snr_definition": "S=(QRS p-p)^2/8 (median, ADC counts), N=mean square of NSTDB noise",
                "qrs_pp_counts": round(qrs_pp, 1), "nstdb": used,
                "mains": None, "ecg_leadoff_events": 0,
                "removed_2026_12_07": "50 Hz mains hum and lead disconnects (NSTDB noise only)", "gsr_severity_sd": gsr_severity(snr),
                "artefacts_file": "artefacts.csv",
            },
        })
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{out.name}: SYNTHETIC; ECG target {snr} dB, achieved {achieved:.2f} dB "
              f"(QRS p-p {qrs_pp:.0f} counts); {len(arts)} artefacts injected; seed {seed}")


if __name__ == "__main__":
    main()
