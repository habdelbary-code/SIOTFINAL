"""Turn dashboard feedback ratings into training-style rows.

Run (Docker running): python analysis/export_feedback.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from app import config  # noqa: E402
from app.processing import feedback as fb  # noqa: E402
from app.storage import questdb as db  # noqa: E402

FEEDBACK_DIR = REPO_ROOT / "data" / "raw" / "feedback"
LOAD_FIELDS = ["session", "source_session", "kind", "synthetic", "environment", "block", "task", "window",
               "is_baseline", "ecg_gate_ok", "hrv20_start_utc_ms", "d_rmssd20_ms", "d_phasic_auc20", "rtlx"]
FATIGUE_FIELDS = ["recording", "period", "activity", "time_on_task_min", "mental_fatigue", "rtlx",
                  "rmssd_5min_ms", "rr_pairs", "gate_coverage", "usable", "median_hr_bpm"]


def synthetic_sessions() -> set[str]:
    with db.cursor() as cur:
        cur.execute(f"SELECT DISTINCT session_id, device FROM {config.T_ECG}")
        return {sid for sid, dev in cur.fetchall() if "SYNTHETIC" in str(dev)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export dashboard feedback as training rows.")
    ap.add_argument("--include-synthetic", action="store_true",
                    help="also export test sessions (pipeline testing only; needs --out)")
    ap.add_argument("--out", type=Path, default=FEEDBACK_DIR)
    args = ap.parse_args()
    if args.include_synthetic and args.out.resolve() == FEEDBACK_DIR.resolve():
        sys.exit("--include-synthetic needs a separate --out folder (never the default training input).")

    fake = synthetic_sessions()
    rated = [f for f in db.fetch_feedback(days=3650) if f["answer"] == "no" and f["rtlx"] is not None]
    load_rows, fat_rows, skipped = [], [], 0
    for i, f in enumerate(rated):
        sid = f["session_id"]
        if not args.include_synthetic and ("SYNTHETIC" in sid or sid in fake):
            skipped += 1
            continue
        preds = db.fetch_predictions(sid, f["span_start_ms"])
        rows = fb.label_rows(preds, f["span_start_ms"], f["span_end_ms"], f["rtlx"])
        block = f"{sid}|fb{f['ts_ms']}"
        for k, r in enumerate(rows):
            load_rows.append({"session": f"live:{sid}", "source_session": sid, "kind": "feedback",
                              "synthetic": "SYNTHETIC" in sid or sid in fake, "environment": "live",
                              "block": block, "task": "feedback", "window": k, "is_baseline": False,
                              "ecg_gate_ok": True,
                              "hrv20_start_utc_ms": r["ts_ms"] - (config.INGEST_LAG_S + config.SPAN_S) * 1000,
                              "d_rmssd20_ms": r["d_rmssd20_ms"], "d_phasic_auc20": r["d_phasic_auc20"],
                              "rtlx": r["rtlx"]})
        tot = [p["time_on_task_min"] for p in preds if f["span_start_ms"] <= p["ts_ms"] < f["span_end_ms"]
               and p["state"] == "recording" and p["time_on_task_min"] is not None]
        if tot and f["fatigue_rating"] is not None:
            fat_rows.append({"recording": sid, "period": f"fb{i}", "activity": "live (dashboard feedback)",
                             "time_on_task_min": round(float(np.mean(tot)), 2),
                             "mental_fatigue": float(f["fatigue_rating"]), "rtlx": float(f["rtlx"]),
                             "rmssd_5min_ms": float("nan"), "rr_pairs": 0, "gate_coverage": float("nan"),
                             "usable": False, "median_hr_bpm": None})

    args.out.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (("load_rows.csv", LOAD_FIELDS, load_rows), ("fatigue_rows.csv", FATIGUE_FIELDS, fat_rows)):
        with open(args.out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rated)} rated answers ({skipped} from test sessions skipped): "
          f"{len(load_rows)} load rows from {len({r['block'] for r in load_rows})} ratings, "
          f"{len(fat_rows)} fatigue rows -> {args.out}")


if __name__ == "__main__":
    main()
