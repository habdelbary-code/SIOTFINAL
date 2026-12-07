"""Summarise ECG quality per session: heart rate and the share of RR intervals rejected."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import improve_load_model as I  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "ecg_rr_rejection.json"
PHASES = ("calibration", "baseline", "1-back", "rest_1", "2-back", "rest_2", "3-back")


def main() -> None:
    rows, tot_rr, tot_rej, all_ok_rr = [], 0, 0, []
    for sd in I.own_dirs():
        spans = L.phase_spans(L.read_rows(sd / "events.csv"))
        t_e, x_e = L.load_signal(sd / "ecg.csv")
        E = L.ecg_rr(t_e, x_e)
        inside = np.zeros(len(E["rr"]), dtype=bool)
        for n in PHASES:
            if n in spans:
                a, b = spans[n]
                inside |= (E["rr_end"] >= a) & (E["rr_end"] < b)
        rr, ok = E["rr"][inside], E["rr_ok"][inside]
        n_rej = int((~ok).sum())
        rows.append({"session": sd.name, "rr_intervals": int(rr.size), "rejected": n_rej,
                     "rejected_pct": round(100 * n_rej / rr.size, 1) if rr.size else None,
                     "mean_hr_bpm": round(60000 / float(rr[ok].mean()), 1) if ok.any() else None})
        tot_rr, tot_rej = tot_rr + rr.size, tot_rej + n_rej
        all_ok_rr.append(rr[ok])
    pct = [r["rejected_pct"] for r in rows if r["rejected_pct"] is not None]
    hr = [r["mean_hr_bpm"] for r in rows if r["mean_hr_bpm"] is not None]
    summary = {"sessions": len(rows), "rr_intervals": int(tot_rr), "rejected": int(tot_rej),
               "pooled_rejected_pct": round(100 * tot_rej / tot_rr, 1),
               "per_session_rejected_pct_range": [min(pct), max(pct)],
               "per_session_rejected_pct_median": round(float(np.median(pct)), 1),
               "pooled_mean_hr_bpm": round(60000 / float(np.concatenate(all_ok_rr).mean()), 1),
               "per_session_hr_bpm_range": [min(hr), max(hr)]}
    OUT.write_text(json.dumps({"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                               "script": "analysis/ecg_rr_rejection.py", "summary": summary, "sessions": rows},
                              indent=2), encoding="utf-8")
    print(f"{'session':<34}{'RR':>7}{'rejected':>10}{'%':>7}{'HR bpm':>9}")
    for r in rows:
        print(f"{r['session']:<34}{r['rr_intervals']:>7}{r['rejected']:>10}{r['rejected_pct']:>7}{r['mean_hr_bpm']:>9}")
    print(json.dumps(summary, indent=2))
    print(f"Saved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
