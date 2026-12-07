"""Convert a session recorded with the original protocol to the current session format.

Run: python analysis/harmonise_session.py data/raw/sessions/<id>   (dry run; add --apply to archive and rewrite)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from fix_pico_timestamps import read_csv, utc_iso, write_csv_atomic  # noqa: E402  shared repair helpers

ARCHIVE_DIR = REPO_ROOT / "data" / "raw" / "archive"

# Must match PROTOCOL in app/tools/session_recorder.py.
TARGET_DURATION_S = {
    "calibration": 120, "baseline": 60, "1-back": 60, "rest_1": 60,
    "2-back": 60, "rest_2": 60, "3-back": 60,
}
# Must match TLX_SCALES in app/tools/session_recorder.py.
KEPT_TLX = ("mental", "performance", "effort", "frustration")
DROPPED_TLX = ("physical", "temporal")


def keep_windows(events: list[list[str]]) -> list[tuple[int, int, str]]:
    """Time windows to keep, [start_ms, end_ms), built from events.csv rows
    (utc_ms, utc_iso, event, detail). Phases are cut to their target length;
    TLX pauses run from tlx_start to tlx_submitted."""
    windows, starts, tlx_open = [], {}, None
    for t, _iso, ev, detail in events:
        t = int(t)
        if ev == "phase_start":
            starts[detail] = t
        elif ev == "phase_end":
            s = starts[detail]
            windows.append((s, min(t, s + TARGET_DURATION_S[detail] * 1000), detail))
        elif ev == "tlx_start":
            tlx_open = (t, detail)
        elif ev == "tlx_submitted" and tlx_open:
            windows.append((tlx_open[0], t, f"tlx_{tlx_open[1]}"))
            tlx_open = None
    missing = set(TARGET_DURATION_S) - {name for *_, name in windows}
    if missing:
        sys.exit(f"Session is missing phases {sorted(missing)}; refusing to harmonise an incomplete session.")
    return sorted(windows)


def in_any(t: int, windows: list[tuple[int, int, str]]) -> bool:
    return any(s <= t < e for s, e, _ in windows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--apply", action="store_true", help="actually archive and rewrite (default: dry run)")
    args = ap.parse_args()
    sd: Path = args.session_dir.resolve()

    meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
    if "harmonised" in meta:
        sys.exit(f"{sd.name} is already harmonised ({meta['harmonised']['date_utc']}); nothing to do.")
    tlx_header, tlx_rows = read_csv(sd / "tlx.csv")
    if not set(DROPPED_TLX) <= set(tlx_header):
        sys.exit("tlx.csv has no physical/temporal columns; this session already uses the new format.")

    ev_header, events = read_csv(sd / "events.csv")
    windows = keep_windows(events)

    # Trimming compares Pico sample times with laptop event times, so the
    # Pico timestamps must be correct first (analysis/fix_pico_timestamps.py).
    with open(sd / "ecg.csv", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        first_t, first_recv = (int(x) for x in next(r)[:2])
    if abs(first_recv - first_t) > 60_000:
        sys.exit("Pico timestamps are not aligned with laptop time; run analysis/fix_pico_timestamps.py first.")

    # --- signals: keep rows whose Pico timestamp falls in a kept window -------
    signals = {}
    for stream in ("ecg", "gsr"):
        header, rows = read_csv(sd / f"{stream}.csv")
        kept = [r for r in rows if in_any(int(r[0]), windows)]
        signals[stream] = (header, rows, kept)

    # --- TLX: drop 2 scales, recompute the unweighted mean --------------------
    idx = {c: i for i, c in enumerate(tlx_header)}
    new_tlx_header = [c for c in tlx_header if c not in DROPPED_TLX]
    new_tlx_rows, new_scores = [], {}
    for r in tlx_rows:
        score = sum(float(r[idx[k]]) for k in KEPT_TLX) / len(KEPT_TLX)
        new_scores[r[idx["task"]]] = score
        out = {c: r[idx[c]] for c in new_tlx_header}
        out["rtlx"] = f"{score:.2f}"
        new_tlx_rows.append([out[c] for c in new_tlx_header])

    # --- events: move phase_end to the trimmed end, update TLX scores, drop
    # events (e.g. stream drop-outs) that fall in trimmed-out time -----------
    win_end = {name: e for _s, e, name in windows}
    new_events, dropped_events = [], []
    for t, iso, ev, detail in events:
        ti = int(t)
        if ev == "phase_end":
            te = win_end[detail]
            new_events.append([te, utc_iso(te), ev, detail])
        elif ev == "tlx_submitted":
            task = detail.split()[0]
            new_events.append([ti, iso, ev, f"{task} rtlx={new_scores[task]:.1f}"])
        elif ev in ("session_start", "phase_start", "tlx_start", "session_end") or in_any(ti, windows):
            new_events.append([ti, iso, ev, detail])
        else:
            dropped_events.append(f"{iso} {ev} {detail}".strip())
    new_events.sort(key=lambda r: int(r[0]))  # stable: keeps same-ms order

    # --- report (counts and derived scores only -- no raw signal values) ------
    print(f"Session: {sd.name}  ({'APPLY' if args.apply else 'DRY RUN, nothing written'})")
    print("Kept windows:")
    for s, e, name in windows:
        print(f"  {name:<12} {utc_iso(s)}  {(e - s) / 1000:6.1f} s")
    for stream, (_h, rows, kept) in signals.items():
        print(f"{stream.upper()} rows: {len(rows)} -> {len(kept)}")
    print(f"TLX columns: {len(tlx_header)} -> {len(new_tlx_header)} (dropped {', '.join(DROPPED_TLX)})")
    for task, score in new_scores.items():
        print(f"  {task}: rtlx (4-scale) = {score:.2f}")
    print(f"Events: {len(events)} -> {len(new_events)}; dropped (in trimmed-out time): {dropped_events or 'none'}")

    if not args.apply:
        print("\nRe-run with --apply to archive the original and rewrite the session.")
        return

    # --- archive the original, verify the copy, then rewrite -------------------
    # "_before_harmonise": "_original" is used by fix_pico_timestamps.py for the
    # untouched recording; this copy is the timestamp-corrected, untrimmed state.
    archive = ARCHIVE_DIR / f"{sd.name}_before_harmonise"
    if archive.exists():
        sys.exit(f"Archive {archive} already exists; refusing to overwrite it.")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(sd, archive)
    for f in sd.iterdir():
        if f.stat().st_size != (archive / f.name).stat().st_size:
            sys.exit(f"Archive copy of {f.name} differs in size; aborting before any rewrite.")
    print(f"Original archived to {archive.relative_to(REPO_ROOT)}")

    for stream, (header, _rows, kept) in signals.items():
        write_csv_atomic(sd / f"{stream}.csv", header, kept)
    write_csv_atomic(sd / "tlx.csv", new_tlx_header, new_tlx_rows)
    write_csv_atomic(sd / "events.csv", ev_header, new_events)

    original_protocol = meta["protocol"]
    meta["protocol"] = [{**p, "duration_s": TARGET_DURATION_S[p["name"]]} for p in original_protocol]
    meta["sample_counts"] = {s: len(kept) for s, (_h, _r, kept) in signals.items()}
    meta["tlx_scales"] = list(KEPT_TLX)
    meta["harmonised"] = {
        "date_utc": utc_iso(int(datetime.now(timezone.utc).timestamp() * 1000)),
        "script": "analysis/harmonise_session.py",
        "original_archived_at": str(archive.relative_to(REPO_ROOT)),
        "original_protocol": original_protocol,
        "original_tlx_scales": [c for c in tlx_header if c in KEPT_TLX + DROPPED_TLX],
        "trim_rule": "first 60 s of each baseline/n-back/rest kept; calibration and TLX pauses unchanged; "
                     "timestamps not shifted (trimmed time appears as gaps)",
        "dropped_events": dropped_events,
        "caveat": "TLX ratings were given after 3-min tasks, not 1-min tasks",
    }
    tmp = sd / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, sd / "meta.json")
    print("Session rewritten. Check: headers now match later sessions; meta.json has a 'harmonised' block.")


if __name__ == "__main__":
    main()
