"""Repair the timestamps of sessions recorded with the earlier, buggy Pico firmware.

Run: python analysis/fix_pico_timestamps.py data/raw/sessions/<id>   (dry run; add --apply to archive and rewrite)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import shutil
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = REPO_ROOT / "data" / "raw" / "archive"

EPOCH_BUG_MS = 946_684_800_000      # 2000-01-01 minus 1970-01-01, in ms
ECG_DT, GSR_DT = 4, 100             # old firmware: round(1000/250), round(1000/10) ms
GSR_AFTER_ECG_MS = GSR_DT - ECG_DT  # next GSR batch starts X+100, next ECG batch X+4
LOWER_PCTL = 0.995                  # ignores late-stamped batches (<0.5% of rows)
LOSS_TOL_MS = 50                    # allowed upward step in min(e) before calling it loss
MIN_PAIR_AGREEMENT = 0.80


def utc_iso(ms: float) -> str:
    return (datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        return next(r), list(r)


def write_csv_atomic(path: Path, header, rows) -> None:
    """Write to a temp file then rename, so a crash can't leave a half-written session file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def message_starts(rows) -> list[tuple[int, int]]:
    """(first row index, recv_utc_ms) of each MQTT message: consecutive rows
    sharing one laptop receive time came from one message."""
    out = [(0, int(rows[0][1]))]
    for i in range(1, len(rows)):
        if rows[i][1] != rows[i - 1][1]:
            out.append((i, int(rows[i][1])))
    return out


def solve_ecg(ecg_rows) -> tuple[float, dict]:
    e = [int(r[0]) - EPOCH_BUG_MS - i * ECG_DT for i, r in enumerate(ecg_rows)]
    H = min(e) + 1000 + ECG_DT
    below = sorted(x for x in e if x < H)
    L = below[int(LOWER_PCTL * (len(below) - 1))]
    # Loss check: min(e) in every tenth of the session must equal the overall min.
    n = len(e)
    steps = [min(e[k * n // 10:(k + 1) * n // 10]) + 1000 + ECG_DT - H for k in range(10)]
    if max(steps) > LOSS_TOL_MS:
        sys.exit(f"  ECG looks like it lost samples (min(e) steps {steps} ms); not repairing automatically.")
    late = sum(1 for x in e if x >= H)
    return (L + H) / 2, {"uncertainty_ms": (H - L) / 2, "late_stamped_rows": late,
                         "loss_check_steps_ms": steps}


def solve_gsr(ecg_rows, gsr_rows, T_ecg: float) -> tuple[float, dict]:
    em, gm = message_starts(ecg_rows), message_starts(gsr_rows)
    e_recv = [r for _i, r in em]
    cands = []
    for j in range(1, len(gm)):
        m = bisect.bisect_right(e_recv, gm[j - 1][1]) - 1  # ECG message just before previous GSR one
        if 0 <= m < len(em) - 1:
            cands.append(round(T_ecg + em[m + 1][0] * ECG_DT + GSR_AFTER_ECG_MS - gm[j][0] * GSR_DT))
    T, votes = Counter(cands).most_common(1)[0]
    agreement = votes / len(cands)
    eg = [int(r[0]) - EPOCH_BUG_MS - i * GSR_DT for i, r in enumerate(gsr_rows)]
    lo, hi = sorted(eg)[int((1 - LOWER_PCTL) * len(eg))] - 1000, min(eg) + 1000 + GSR_DT
    if agreement < MIN_PAIR_AGREEMENT or not (lo <= T < hi):
        sys.exit(f"  GSR pairing unreliable (agreement {agreement:.0%}, T outside own bounds: "
                 f"{not lo <= T < hi}); not repairing automatically.")
    return T, {"pairing_agreement": round(agreement, 4), "pairs": len(cands)}


def build_rows(rows, T: float, dt: int, start_ms: int, b_ms, b_lab, d: dict):
    out = []
    for i, r in enumerate(rows):
        t = round(T + i * dt)
        if t < start_ms:
            continue  # the recorder skips samples from before Start
        k = bisect.bisect_right(b_ms, t) - 1
        out.append([t, r[1], r[2], b_lab[k] if k >= 0 else "pre_start"])
    ts = [r[0] for r in out]
    lat = [int(r[1]) - r[0] for r in out]
    d.update({
        "rows_before_start_dropped": len(rows) - len(out),
        "monotonic": all(b > a for a, b in zip(ts, ts[1:])),
        "duplicates": len(ts) - len(set(ts)),
        "recv_minus_t_ms": {"min": min(lat), "median": statistics.median(lat), "max": max(lat)},
        "label_counts": dict(Counter(r[3] for r in out)),
    })
    return out


def boundaries_from_events(events, protocol):
    """Sorted (utc_ms, label) phase boundaries, as the recorder builds them."""
    label_of = {p["name"]: p["label"] for p in protocol}
    out = []
    for t, _iso, ev, detail in events:
        if ev == "phase_start":
            out.append((int(t), label_of[detail]))
        elif ev == "tlx_start":
            out.append((int(t), "tlx"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Repair Pico timestamps in recorded sessions.")
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--apply", action="store_true", help="archive originals and rewrite (default: dry run)")
    args = ap.parse_args()

    for sd in (p.resolve() for p in args.sessions):
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        print(f"\n=== {sd.name}  ({'APPLY' if args.apply else 'DRY RUN, nothing written'})")
        if "timestamps_corrected" in meta:
            print("  already corrected; skipping")
            continue

        _eh, events = read_csv(sd / "events.csv")
        bounds = boundaries_from_events(events, meta["protocol"])
        b_ms, b_lab = [b[0] for b in bounds], [b[1] for b in bounds]
        start_ms = next(int(t) for t, _i, ev, _d in events if ev == "session_start")

        ecg_h, ecg = read_csv(sd / "ecg.csv")
        gsr_h, gsr = read_csv(sd / "gsr.csv")
        for name, rows in (("ecg", ecg), ("gsr", gsr)):
            skew = int(rows[0][0]) - int(rows[0][1])
            if not EPOCH_BUG_MS - 60_000 < skew < EPOCH_BUG_MS + 60_000:
                sys.exit(f"  {name}: timestamps don't show the 30-year bug; refusing to change them.")

        T_ecg, d_ecg = solve_ecg(ecg)
        T_gsr, d_gsr = solve_gsr(ecg, gsr, T_ecg)
        d_gsr["uncertainty_ms"] = d_ecg["uncertainty_ms"]  # inherited via pairing
        out = {"ecg": (ecg_h, build_rows(ecg, T_ecg, ECG_DT, start_ms, b_ms, b_lab, d_ecg), len(ecg)),
               "gsr": (gsr_h, build_rows(gsr, T_gsr, GSR_DT, start_ms, b_ms, b_lab, d_gsr), len(gsr))}
        diags = {"ecg": d_ecg, "gsr": d_gsr}

        for s, (_h, rows, n_in) in out.items():
            d = diags[s]
            extra = (f"late-stamped rows ignored {d['late_stamped_rows']}" if s == "ecg"
                     else f"pairing agreement {d['pairing_agreement']:.1%} of {d['pairs']}")
            print(f"  {s.upper()}: {n_in} -> {len(rows)} rows (dropped before start "
                  f"{d['rows_before_start_dropped']}); abs. uncertainty +/-{d['uncertainty_ms']:.0f} ms; {extra}")
            print(f"    monotonic {d['monotonic']}, duplicates {d['duplicates']}, "
                  f"{utc_iso(rows[0][0])} .. {utc_iso(rows[-1][0])}")
            print(f"    laptop recv - Pico t (ms): min {d['recv_minus_t_ms']['min']} / median "
                  f"{d['recv_minus_t_ms']['median']:.0f} / max {d['recv_minus_t_ms']['max']}")
            print(f"    labels {d['label_counts']}")

        if not all(d["monotonic"] and d["duplicates"] == 0 for d in diags.values()):
            sys.exit("  sanity check failed (non-monotonic or duplicate timestamps); nothing written.")
        if not args.apply:
            continue

        archive = ARCHIVE_DIR / f"{sd.name}_original"
        if archive.exists():
            sys.exit(f"  archive {archive} already exists; refusing to overwrite it.")
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copytree(sd, archive)
        for f in sd.iterdir():
            if f.stat().st_size != (archive / f.name).stat().st_size:
                sys.exit(f"  archive copy of {f.name} differs; aborting before any rewrite.")
        print(f"  original archived to {archive.relative_to(REPO_ROOT)}")
        for s, (header, rows, _n) in out.items():
            write_csv_atomic(sd / f"{s}.csv", header, rows)
        meta["sample_counts"] = {s: len(out[s][1]) for s in out}
        meta["timestamps_corrected"] = {
            "date_utc": utc_iso(datetime.now(timezone.utc).timestamp() * 1000),
            "script": "analysis/fix_pico_timestamps.py",
            "original_archived_at": str(archive.relative_to(REPO_ROOT)),
            "bugs": ["epoch offset 946684800 s added twice", "batch t0 had 1 s resolution, read after publish"],
            "method": "fixed sampling grid per stream; ECG start from whole-second bounds; GSR tied to ECG "
                      "by ECG/GSR message pairing; labels reassigned from events.csv; pre-start samples dropped",
            "diagnostics": diags,
        }
        tmp = sd / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, sd / "meta.json")
        print("  rewritten")


if __name__ == "__main__":
    main()
