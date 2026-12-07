"""Download and read the MIT-BIH Noise Stress Test Database noise records (bw, em, ma).

Run: python analysis/nstdb.py   (download if missing + verify)
Data: MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984), https://physionet.org/content/nstdb/1.0.0/, ODC-By 1.0.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NSTDB_DIR = REPO_ROOT / "data" / "external" / "nstdb"   # gitignored
BASE_URL = "https://physionet.org/files/nstdb/1.0.0/"
RECORDS = ("bw", "em", "ma")


def fetch(dest: Path = NSTDB_DIR) -> None:
    """Download the three noise records (~5.7 MB) if not already present."""
    dest.mkdir(parents=True, exist_ok=True)
    for rec in RECORDS:
        for ext in ("hea", "dat"):
            f = dest / f"{rec}.{ext}"
            if not f.exists():
                urllib.request.urlretrieve(BASE_URL + f.name, f)


def read_header(path: Path) -> dict:
    lines = [ln.split() for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    name, n_sig, fs, n_samp = lines[0][:4]
    sigs = []
    for ln in lines[1:1 + int(n_sig)]:
        gain = float(ln[2].split("(")[0].split("/")[0])
        sigs.append({"file": ln[0], "fmt": ln[1], "gain": gain or 200.0,  # 0 -> WFDB default 200 adu/mV
                     "adc_res": int(ln[3]), "adc_zero": int(ln[4]),
                     "init": int(ln[5]), "checksum": int(ln[6]), "desc": " ".join(ln[8:])})
    return {"record": name, "n_sig": int(n_sig), "fs_hz": float(fs), "n_samples": int(n_samp), "signals": sigs}


def read_212(dat: Path, n_sig: int, n_samples: int) -> np.ndarray:
    """Format 212: pairs of 12-bit two's-complement samples packed in 3 bytes.
    byte0 = low 8 bits of s0; byte1 low nibble = high 4 bits of s0,
    high nibble = high 4 bits of s1; byte2 = low 8 bits of s1."""
    raw = np.fromfile(dat, dtype=np.uint8)
    b = raw[: (len(raw) // 3) * 3].reshape(-1, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    flat = np.empty(2 * len(b), dtype=np.int32)
    flat[0::2], flat[1::2] = s0, s1
    flat[flat > 2047] -= 4096  # 12-bit two's complement
    return flat[: n_sig * n_samples].reshape(n_samples, n_sig)


def load(rec: str, verify: bool = True) -> tuple[np.ndarray, float]:
    """Return (signals in mV, shape [n_samples, n_sig]; fs_hz)."""
    h = read_header(NSTDB_DIR / f"{rec}.hea")
    adu = read_212(NSTDB_DIR / f"{rec}.dat", h["n_sig"], h["n_samples"])
    if verify:
        for k, s in enumerate(h["signals"]):
            col = adu[:, k]
            chk = int(col.sum()) & 0xFFFF
            chk = chk - 0x10000 if chk > 0x7FFF else chk  # header stores a signed 16-bit sum
            if col[0] != s["init"] or chk != s["checksum"]:
                raise ValueError(f"{rec} signal {k}: init {col[0]} vs {s['init']}, "
                                 f"checksum {chk} vs {s['checksum']} -- decoding is wrong")
    mv = (adu - np.array([s["adc_zero"] for s in h["signals"]])) / np.array([s["gain"] for s in h["signals"]])
    return mv, h["fs_hz"]


if __name__ == "__main__":
    fetch()
    for r in RECORDS:
        try:
            x, fs = load(r)
        except ValueError as e:
            sys.exit(str(e))
        print(f"{r}: verified (init + checksum OK), {x.shape[0]} samples x {x.shape[1]} ch @ {fs:.0f} Hz "
              f"= {x.shape[0] / fs / 60:.1f} min; RMS per channel {np.sqrt((x ** 2).mean(0)).round(3)} mV")
