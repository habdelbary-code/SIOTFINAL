"""Fit the multiple linear regression cognitive-load model: RTLX = b0 + b1*dRMSSD20 + b2*dPhasicAUC20.

Run: python analysis/fit_cognitive_load_mlr.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from app.processing import gsr as gsrp  # noqa: E402
from app.processing import hrv  # noqa: E402

SESSIONS_DIR = REPO_ROOT / "data" / "raw" / "sessions"
OUT_DIR = REPO_ROOT / "data" / "processed" / "cognitive_load"
CONTINUOUS_DIR = REPO_ROOT / "data" / "raw" / "continuous"   # field recordings
BASELINE_PERIOD = -1          # continuous_recorder.py rest-baseline samples
MIN_OWN_BASELINE_S = 120      # use a field recording's own baseline if >= 2 min of it
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"                  # SYNTHETIC noisy copies
# Field recordings left out (data stays on disk; --include-all overrides). Empty = use all.
EXCLUDED_RECORDINGS: dict[str, str] = {}

WINDOW_MS = 10_000            # 10 s feature windows
MIN_RR_PER_WINDOW = 5         # fewer valid RR intervals -> RMSSD not computed
MIN_GSR_COVERAGE = 0.9        # fraction of expected GSR samples a window needs
TASKS = ("1-back", "2-back", "3-back")
BASELINE = "baseline"
# Feature sets (--features); compared in analysis/compare_models.py.
#   hrv20_gsr20 (FINAL): 20 s dRMSSD + 20 s dphasic AUC. RMSSD over 20 s (~20 beats rather
#                than ~10) reduces chance noise [HRV21]; one row per 20 s span (TWENTY_S_ROWS).
#   hrv20_gsr:   20 s dRMSSD + 10 s dphasic AUC.     gsr: 10 s dphasic AUC only.
#   hrv_gsr:     10 s dRMSSD + 10 s dphasic AUC (the logbook's original design).
#   hr20_gsr20:  heart-rate delta instead of RMSSD (HR rises with effort: general
#                knowledge, not verified; see [HRVCL19]).
#   range10:     within-10 s range of valid RR and of phasic GSR, no deltas; rest
#                windows added as rows with RTLX = 0.
FEATURE_SETS = {"range10": ("rr_range_ms", "gsr_range"),
                "hrv20_gsr": ("d_rmssd20_ms", "d_phasic_auc"),
                "hrv20_gsr20": ("d_rmssd20_ms", "d_phasic_auc20"),
                "hr20_gsr20": ("d_hr20_bpm", "d_phasic_auc20"),
                "gsr": ("d_phasic_auc",), "hrv_gsr": ("d_rmssd_ms", "d_phasic_auc")}
TWENTY_S_ROWS = {"hrv20_gsr20", "hr20_gsr20"}
BASELINE_AS_ZERO = {"range10"}   # feature sets that train on rest windows labelled RTLX = 0
ECG_FEATURE_PREFIXES = ("d_rmssd", "rr_range", "d_hr")   # features that depend on the ECG quality gate
BASELINE_RTLX = 0.0
MODEL_PATHS = {"range10": REPO_ROOT / "models" / "cognitive_load_range10_mlr.json",
               "hrv20_gsr": REPO_ROOT / "models" / "cognitive_load_hrv20_gsr_mlr.json",
               "hrv20_gsr20": REPO_ROOT / "models" / "cognitive_load_hrv20_gsr20_mlr.json",
               "hr20_gsr20": REPO_ROOT / "models" / "cognitive_load_hr20_gsr20_mlr.json",
               "gsr": REPO_ROOT / "models" / "cognitive_load_gsr_lr.json",
               "hrv_gsr": REPO_ROOT / "models" / "cognitive_load_mlr.json"}
FEATURES = FEATURE_SETS["hrv20_gsr20"]   # reassigned in main() from --features


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_signal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_rows(path)
    t = np.array([int(r["utc_ms"]) for r in rows], dtype=np.int64)
    x = np.array([float(r["adc_counts"]) for r in rows])
    return t, x


def contiguous_segments(t: np.ndarray, dt_ms: float) -> list[slice]:
    """Split where samples are missing (e.g. trimmed-out time in session 1),
    because filters and RR intervals must not span a gap."""
    breaks = np.where(np.diff(t) > 2 * dt_ms)[0] + 1
    edges = np.concatenate(([0], breaks, [len(t)]))
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def phase_spans(events: list[dict]) -> dict[str, tuple[int, int]]:
    starts, spans = {}, {}
    for e in events:
        if e["event"] == "phase_start":
            starts[e["detail"]] = int(e["utc_ms"])
        elif e["event"] == "phase_end":
            spans[e["detail"]] = (starts[e["detail"]], int(e["utc_ms"]))
    return spans


def windows(span: tuple[int, int]) -> list[tuple[int, int]]:
    a, b = span
    # +500 ms slack: phases last 60.0-60.1 s, so a 60 s phase gives 6 windows.
    return [(s, s + WINDOW_MS) for s in range(a, b - WINDOW_MS + 500, WINDOW_MS)]


# ----------------------------------------------------------------------
# Per-session features
# ----------------------------------------------------------------------
# These functions are also imported by analysis/robustness_test.py, so the
# noise stress test measures exactly the pipeline the model is fitted with.
def ecg_rr(t_e: np.ndarray, x_e: np.ndarray) -> dict:
    """ECG -> Pan-Tompkins R peaks -> RR intervals, per contiguous segment."""
    dt_e = float(np.median(np.diff(t_e)))
    fs_e = 1000.0 / dt_e
    peak_t, rr, rr_end, rr_ok, seg_id = [], [], [], [], []
    for k, seg in enumerate(contiguous_segments(t_e, dt_e)):
        idx = hrv.pan_tompkins(x_e[seg], fs_e)
        pt = t_e[seg][idx]
        peak_t.append(pt)
        r = np.diff(pt).astype(float)
        rr.append(r)
        rr_end.append(pt[1:])
        rr_ok.append(hrv.clean_rr(r))
        seg_id.append(np.full(len(r), k))
    out = {k: np.concatenate(v) for k, v in
           (("peak_t", peak_t), ("rr", rr), ("rr_end", rr_end), ("rr_ok", rr_ok), ("seg_id", seg_id))}
    out.update({"fs": fs_e, "t": t_e, "x": x_e})
    return out


def window_ecg_ok(E: dict, a: int, b: int) -> bool:
    """ECG quality gate (hrv.ecg_quality, the same check as the live recorders)
    on the raw ECG in [a, b). Windows that fail are excluded everywhere
    because movement noise otherwise leaks into RMSSD."""
    cache = E.setdefault("_gate_cache", {})  # 20 s HRV re-checks the same 10 s windows
    if (a, b) not in cache:
        s = (E["t"] >= a) & (E["t"] < b)
        if s.sum() < MIN_GSR_COVERAGE * (b - a) * E["fs"] / 1000:  # same 90% coverage rule as GSR
            cache[(a, b)] = False
        else:
            cache[(a, b)] = bool(hrv.ecg_quality(E["x"][s], E["fs"])["ok"])
    return cache[(a, b)]


def rmssd_gated(E: dict, a: int, b: int) -> float:
    """RMSSD (ms) over a longer span [a, b) (e.g. 20 s), using only RR intervals
    that end in 10 s sub-windows passing the ECG gate. The valid-RR minimum
    scales with span length (MIN_RR_PER_WINDOW per 10 s)."""
    keep = np.zeros(len(E["rr_end"]), dtype=bool)
    for s in range(a, b, WINDOW_MS):
        e = min(s + WINDOW_MS, b)
        if window_ecg_ok(E, s, e):
            keep |= (E["rr_end"] >= s) & (E["rr_end"] < e)
    sel = np.where(keep)[0]
    if len(sel) < 2:
        return float("nan")
    valid = E["rr_ok"][sel]
    if valid.sum() < MIN_RR_PER_WINDOW * (b - a) / WINDOW_MS:
        return float("nan")
    adjacent = (np.diff(sel) == 1) & (E["seg_id"][sel][1:] == E["seg_id"][sel][:-1])
    d = np.diff(E["rr"][sel])[valid[:-1] & valid[1:] & adjacent]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")


def hr_gated(E: dict, a: int, b: int) -> float:
    """Median heart rate (bpm) over [a, b) from VALID RR intervals ending in 10 s
    sub-windows that pass the ECG gate; same minimum RR count as rmssd_gated.
    Median, not mean, so one missed/extra beat doesn't move it much."""
    keep = np.zeros(len(E["rr_end"]), dtype=bool)
    for s in range(a, b, WINDOW_MS):
        e = min(s + WINDOW_MS, b)
        if window_ecg_ok(E, s, e):
            keep |= (E["rr_end"] >= s) & (E["rr_end"] < e)
    rr = E["rr"][keep & E["rr_ok"]]
    if len(rr) < MIN_RR_PER_WINDOW * (b - a) / WINDOW_MS:
        return float("nan")
    return 60000.0 / float(np.median(rr))


def hrv_spans(wins: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """20 s HRV span for each 10 s window: non-overlapping pairs aligned to the phase / stretch start ([w0,w1], [w2,w3],
    ...), so HRV never crosses a phase boundary or a gap. An unpaired last
    window is paired with the one before it."""
    out = []
    for i in range(len(wins)):
        j = i - (i % 2)
        if j + 1 >= len(wins):
            j = max(i - 1, 0)
        out.append((wins[j][0], wins[min(j + 1, len(wins) - 1)][1]))
    return out


def window_rmssd(E: dict, a: int, b: int, gate: bool = True) -> float:
    """RMSSD (ms) from RR intervals ending in [a, b); NaN if the window fails
    the ECG quality gate (when gate=True) or has too few valid RR intervals."""
    if gate and not window_ecg_ok(E, a, b):
        return float("nan")
    sel = np.where((E["rr_end"] >= a) & (E["rr_end"] < b))[0]
    if len(sel) < 2:
        return float("nan")
    valid = E["rr_ok"][sel]
    if valid.sum() < MIN_RR_PER_WINDOW:
        return float("nan")
    # successive pairs must be neighbours in the same contiguous segment
    adjacent = (np.diff(sel) == 1) & (E["seg_id"][sel][1:] == E["seg_id"][sel][:-1])
    pair_ok = valid[:-1] & valid[1:] & adjacent
    d = np.diff(E["rr"][sel])[pair_ok]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")


def gsr_phasic(t_g: np.ndarray, x_g: np.ndarray, scale_sd: float | None = None) -> dict:
    """GSR -> z-score -> fixed orientation (gsrp.GSR_SIGN) -> phasic (per segment).

    scale_sd: divide by this raw-count SD instead of the recording's own. Used for
    field recordings so their phasic AUC is in the same units as the same-day
    reference session whose baseline they are compared with. The shape-based
    sign estimate is still computed and returned, for QC only."""
    dt_g = float(np.median(np.diff(t_g)))
    fs_g = 1000.0 / dt_g
    z = gsrp.zscore(x_g) if scale_sd is None else (x_g - x_g.mean()) / scale_sd
    est_sign, sign_skew = gsrp.orientation(z, fs_g)
    sign = gsrp.GSR_SIGN
    z = sign * z
    ph = np.full(len(z), np.nan)
    for seg in contiguous_segments(t_g, dt_g):
        if seg.stop - seg.start > 30:  # sosfiltfilt needs some padding room
            ph[seg] = gsrp.phasic(z[seg], fs_g)
    return {"t": t_g, "ph": ph, "fs": fs_g, "dt": dt_g, "sign": sign,
            "estimated_sign": est_sign, "skew": sign_skew}


def window_auc(G: dict, a: int, b: int) -> float:
    """Positive phasic AUC in [a, b); NaN if under MIN_GSR_COVERAGE of samples.
    Coverage scales with span length, so 20 s spans need 90% of their samples too."""
    sel = (G["t"] >= a) & (G["t"] < b) & ~np.isnan(G["ph"])
    if sel.sum() < MIN_GSR_COVERAGE * (b - a) / G["dt"]:
        return float("nan")
    return gsrp.phasic_auc(G["ph"][sel], G["fs"])


def gated_window(E: dict, G: dict, a: int, b: int) -> dict:
    """Features of one 10 s window, with the ECG gate result recorded."""
    ok = window_ecg_ok(E, a, b)
    return {"ecg_gate_ok": ok,
            "rmssd_ms": window_rmssd(E, a, b, gate=False) if ok else float("nan"),
            "phasic_auc": window_auc(G, a, b)}


def window_features(E: dict, G: dict, spans: dict) -> tuple[list[dict], dict]:
    """Per n-back 10 s window: RMSSD and phasic AUC over 10 s and over the
    20 s span (hrv_spans) containing it, and their deltas from the mean of this
    session's baseline windows/spans of the same length (gate-passing only).
    Returns (rows, baselines) with baselines keys rmssd, rmssd20, auc, auc20."""
    base_w = windows(spans[BASELINE])
    bl = baseline_values(E, G, base_w)
    rows = []
    # Rest-baseline windows as rows too (is_baseline=True). Only the "range10"
    # feature set uses them (as RTLX = 0); main() drops them for the others.
    for i, ((a, b), (ha, hb)) in enumerate(zip(base_w, hrv_spans(base_w))):
        rows.append(window_row(E, G, a, b, ha, hb, bl) | {"task": BASELINE, "window": i, "is_baseline": True})
    for task in TASKS:
        wins = windows(spans[task])
        for i, ((a, b), (ha, hb)) in enumerate(zip(wins, hrv_spans(wins))):
            rows.append(window_row(E, G, a, b, ha, hb, bl) | {"task": task, "window": i, "is_baseline": False})
    return rows, bl


def window_rr_range(E: dict, a: int, b: int) -> float:
    """Range (max - min, ms) of valid RR intervals ending in [a, b); NaN if the
    window fails the ECG gate or has < MIN_RR_PER_WINDOW valid RR (range10 set)."""
    if not window_ecg_ok(E, a, b):
        return float("nan")
    sel = (E["rr_end"] >= a) & (E["rr_end"] < b) & E["rr_ok"]
    if sel.sum() < MIN_RR_PER_WINDOW:
        return float("nan")
    return float(E["rr"][sel].max() - E["rr"][sel].min())


def window_gsr_range(G: dict, a: int, b: int) -> float:
    """Range (max - min) of the phasic GSR in [a, b), z-units. Independent of the
    GSR sign. NaN if under MIN_GSR_COVERAGE of samples (range10 set)."""
    sel = (G["t"] >= a) & (G["t"] < b) & ~np.isnan(G["ph"])
    if sel.sum() < MIN_GSR_COVERAGE * (b - a) / G["dt"]:
        return float("nan")
    return float(np.ptp(G["ph"][sel]))


def baseline_values(E: dict, G: dict, base_w: list[tuple[int, int]]) -> dict:
    """Mean RMSSD / phasic AUC over rest-baseline 10 s windows and their 20 s
    spans (gate-passing only). Used for n-back baselines and for field
    recordings that have their own rest baseline."""
    base = [gated_window(E, G, a, b) for a, b in base_w]
    base_s = sorted(set(hrv_spans(base_w)))
    with np.errstate(all="ignore"):
        return {"rmssd": float(np.nanmean([w["rmssd_ms"] for w in base] or [np.nan])),
                "auc": float(np.nanmean([w["phasic_auc"] for w in base] or [np.nan])),
                "rmssd20": float(np.nanmean([rmssd_gated(E, a, b) for a, b in base_s] or [np.nan])),
                "auc20": float(np.nanmean([window_auc(G, a, b) for a, b in base_s] or [np.nan])),
                "hr20": float(np.nanmean([hr_gated(E, a, b) for a, b in base_s] or [np.nan]))}


def window_row(E: dict, G: dict, a: int, b: int, ha: int, hb: int, bl: dict) -> dict:
    """All features for one 10 s window [a, b) whose 20 s span is [ha, hb)."""
    w = gated_window(E, G, a, b)
    r20, g20, h20 = rmssd_gated(E, ha, hb), window_auc(G, ha, hb), hr_gated(E, ha, hb)
    return {"window_start_utc_ms": a, **w, "rmssd20_ms": r20, "phasic_auc20": g20,
            "hr20_bpm": h20, "d_hr20_bpm": h20 - bl.get("hr20", float("nan")),
            "hrv20_start_utc_ms": ha,
            "rr_range_ms": window_rr_range(E, a, b), "gsr_range": window_gsr_range(G, a, b),
            "d_rmssd_ms": w["rmssd_ms"] - bl["rmssd"], "d_rmssd20_ms": r20 - bl["rmssd20"],
            "d_phasic_auc": w["phasic_auc"] - bl["auc"], "d_phasic_auc20": g20 - bl["auc20"]}


def session_features(sd: Path, plot: bool = True) -> tuple[list[dict], dict, dict]:
    """Structured n-back session -> window rows, QC, and a reference record
    (start time, baseline values, raw GSR SD) used to baseline field recordings."""
    meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
    events = read_rows(sd / "events.csv")
    tlx = {r["task"]: float(r["rtlx"]) for r in read_rows(sd / "tlx.csv")}
    spans = phase_spans(events)

    t_e, x_e = load_signal(sd / "ecg.csv")
    E = ecg_rr(t_e, x_e)
    t_g, x_g = load_signal(sd / "gsr.csv")
    G = gsr_phasic(t_g, x_g)
    wrows, bl = window_features(E, G, spans)

    # source_session groups a synthetic copy with its real source for CV.
    source = meta.get("synthetic_from", meta["session_id"])
    # Baseline rows get RTLX = 0 (assumption: rest = no load; never rated). range10 only.
    rows = [{"session": meta["session_id"], "source_session": source, "kind": "structured",
             "synthetic": bool(meta.get("synthetic")), "environment": meta["environment"],
             "block": f"{meta['session_id']}|{w['task']}", **w,
             "rtlx": BASELINE_RTLX if w["is_baseline"] else tlx[w["task"]]}
            for w in wrows]
    ref = {"name": meta["session_id"], "start_utc_ms": int(t_e[0]), "baselines": bl,
           "gsr_raw_sd": float(x_g.std())}

    rr, rr_ok = E["rr"], E["rr_ok"]
    hr = 60000.0 / rr[rr_ok] if rr_ok.any() else np.array([np.nan])
    qc = {
        "r_peaks": int(len(E["peak_t"])),
        "rr_rejected_pct": round(float(100 * (1 - rr_ok.mean())), 1) if len(rr_ok) else None,
        "median_hr_bpm": round(float(np.median(hr)), 1),
        "baseline_rmssd_ms": round(bl["rmssd"], 1), "baseline_rmssd20_ms": round(bl["rmssd20"], 1),
        "baseline_phasic_auc": round(bl["auc"], 3), "baseline_phasic_auc20": round(bl["auc20"], 3),
        "gsr_sign": G["sign"], "gsr_estimated_sign": G["estimated_sign"],
        "gsr_sign_skew": round(G["skew"], 2),
        "windows_failing_ecg_gate": sum(not w["ecg_gate_ok"] for w in wrows),
    }
    if plot:
        plot_peaks(sd.name, t_e, x_e, E["peak_t"], spans)
    return rows, qc, ref


def field_features(rd: Path, refs: list[dict]) -> tuple[list[dict], dict]:
    """Field (continuous) recording -> 10 s window rows labelled with the RTLX of
    their 5 min check-in period, so they match the structured rows.

    Baseline: the rest baseline of the most
    recent real structured session earlier on the same UTC day; if none, the
    mean of all session baselines. GSR is scaled by that reference session's
    raw SD so phasic AUC is in the same units as its baseline.
    Windows tile each contiguous stretch of a rated period, never spanning a
    check-in or pause gap."""
    meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    ratings = {int(r["period"]): r for r in read_rows(rd / "ratings.csv")}
    ecg_rows = read_rows(rd / "ecg.csv")
    t_e = np.array([int(r["utc_ms"]) for r in ecg_rows], dtype=np.int64)
    x_e = np.array([float(r["adc_counts"]) for r in ecg_rows])
    per_e = np.array([int(r["period"]) for r in ecg_rows])
    start = int(t_e[0])
    dt_e = float(np.median(np.diff(t_e)))
    E = ecg_rr(t_e, x_e)
    t_g, x_g = load_signal(rd / "gsr.csv")

    # Own rest baseline (continuous recorder, period -1) if at least
    # MIN_OWN_BASELINE_S was recorded: then the recording is treated exactly like
    # an n-back session (own baseline, own GSR z-scaling).
    tb = t_e[per_e == BASELINE_PERIOD]
    base_w = [(a, a + WINDOW_MS) for seg in contiguous_segments(tb, dt_e)
              for a in range(int(tb[seg][0]), int(tb[seg][-1]) - WINDOW_MS + 1, WINDOW_MS)] if len(tb) else []
    if len(base_w) * WINDOW_MS >= MIN_OWN_BASELINE_S * 1000:
        G = gsr_phasic(t_g, x_g)
        bl, ref_name, sd_ref = baseline_values(E, G, base_w), "own_rest_baseline", None
    else:
        day = datetime.fromtimestamp(start / 1000, tz=timezone.utc).date()
        same_day = [r for r in refs if r["start_utc_ms"] < start
                    and datetime.fromtimestamp(r["start_utc_ms"] / 1000, tz=timezone.utc).date() == day]
        if not refs:
            raise ValueError(f"{rd.name}: no own rest baseline (>= {MIN_OWN_BASELINE_S} s) and no "
                             "structured sessions to borrow one from")
        if same_day:
            ref = max(same_day, key=lambda r: r["start_utc_ms"])
            bl, sd_ref, ref_name = ref["baselines"], ref["gsr_raw_sd"], ref["name"]
        else:
            bl = {k: float(np.nanmean([r["baselines"][k] for r in refs])) for k in refs[0]["baselines"]}
            sd_ref = float(np.mean([r["gsr_raw_sd"] for r in refs]))
            ref_name = "mean_of_all_sessions"
        G = gsr_phasic(t_g, x_g, scale_sd=sd_ref)

    rows = []
    if ref_name == "own_rest_baseline":  # own rest windows as RTLX = 0 rows (range10 only)
        for i, ((a, b), (ha, hb)) in enumerate(zip(base_w, hrv_spans(base_w))):
            rows.append({"session": meta["recording_id"], "source_session": meta["recording_id"],
                         "kind": "field", "synthetic": False, "environment": meta["environment"],
                         "block": f"{meta['recording_id']}|baseline", "task": BASELINE, "window": i,
                         **window_row(E, G, a, b, ha, hb, bl), "is_baseline": True, "rtlx": BASELINE_RTLX})
    for k, rt in sorted(ratings.items()):
        idx = np.where(per_e == k)[0]
        if len(idx) == 0:
            continue
        tk = t_e[idx]
        i = 0
        for seg in contiguous_segments(tk, dt_e):
            wins = [(a, a + WINDOW_MS) for a in range(int(tk[seg][0]), int(tk[seg][-1]) - WINDOW_MS + 1, WINDOW_MS)]
            for (a, b), (ha, hb) in zip(wins, hrv_spans(wins)):  # 20 s spans stay inside this stretch
                rows.append({"session": meta["recording_id"], "source_session": meta["recording_id"],
                             "kind": "field", "synthetic": False, "environment": meta["environment"],
                             "block": f"{meta['recording_id']}|p{k}", "task": f"field:{rt['activity']}",
                             "window": i, **window_row(E, G, a, b, ha, hb, bl), "is_baseline": False,
                             "rtlx": float(rt["rtlx"])})
                i += 1
    qc = {"baseline_reference": ref_name, "periods_rated": len(ratings), "windows": len(rows),
          "windows_failing_ecg_gate": sum(not r["ecg_gate_ok"] for r in rows),
          "gsr_scaled_by_reference_sd": round(sd_ref, 1) if sd_ref else "own"}
    return rows, qc


def plot_peaks(name, t, x, peaks, spans) -> None:
    """10 s ECG excerpts with detected R peaks, for checking by eye."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    phases = [p for p in (BASELINE, "1-back", "3-back") if p in spans]
    fig, axes = plt.subplots(len(phases), 1, figsize=(12, 2.6 * len(phases)))
    for ax, p in zip(np.atleast_1d(axes), phases):
        a = spans[p][0] + 20_000
        b = a + WINDOW_MS
        s = (t >= a) & (t < b)
        ax.plot((t[s] - a) / 1000, x[s], lw=0.8)
        pk = peaks[(peaks >= a) & (peaks < b)]
        ax.plot((pk - a) / 1000, np.interp(pk, t, x), "rv", ms=6)
        ax.set_title(f"{p}: 20-30 s, {len(pk)} R peaks detected", fontsize=9)
        ax.set_xlabel("s")
    fig.suptitle(f"{name}: R-peak check (red = detected)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"peaks_{name}.png", dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------
# OLS with ordinary and block-clustered (CR1) standard errors
# ----------------------------------------------------------------------
def ols(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> dict:
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    rss = float(u @ u)
    tss = float(((y - y.mean()) ** 2).sum())
    se = np.sqrt(np.diag(XtX_inv) * rss / (n - p))
    groups = np.unique(clusters)
    G = len(groups)
    meat = sum(np.outer(X[clusters == g].T @ u[clusters == g], X[clusters == g].T @ u[clusters == g])
               for g in groups)
    V_cl = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - p))
    se_cl = np.sqrt(np.diag(V_cl))
    t_n, t_g = stats.t.ppf(0.975, n - p), stats.t.ppf(0.975, G - 1)
    return {
        "beta": beta, "se": se, "se_cl": se_cl,
        "ci": np.c_[beta - t_n * se, beta + t_n * se],
        "ci_cl": np.c_[beta - t_g * se_cl, beta + t_g * se_cl],
        "p": 2 * stats.t.sf(np.abs(beta / se), n - p),
        "p_cl": 2 * stats.t.sf(np.abs(beta / se_cl), G - 1),
        "r2": 1 - rss / tss, "r2_adj": 1 - (rss / (n - p)) / (tss / (n - 1)),
        "rmse": float(np.sqrt(rss / n)), "n": n, "n_blocks": G,
    }


def design(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.array([[1.0] + [r[f] for f in FEATURES] for r in rows])
    y = np.array([r["rtlx"] for r in rows])
    cl = np.array([r["block"] for r in rows])
    return X, y, cl


def loso_cv(rows: list[dict], extra_train: list[dict] | None = None, rated_only: bool = False) -> dict:
    """Leave-one-source-out CV: each real session / field recording is held out
    in turn and predicted by a model fitted on the others. Compared against a
    mean-only model (predict the training mean RTLX).

    extra_train: SYNTHETIC rows added to TRAINING folds only, never to a test
    fold, and never from the held-out source (its noisy copy would leak).
    rated_only: score only test rows with a real RTLX rating (not the
    rest-baseline rows labelled 0), so the score shows whether the model
    separates load levels among tasks, not just rest from task."""
    extra = extra_train or []
    groups = sorted({r["source_session"] for r in rows})
    err_m, err_0, pred, act, per = [], [], [], [], {}
    for g in groups:
        tr = [r for r in rows if r["source_session"] != g] + [r for r in extra if r["source_session"] != g]
        te = [r for r in rows if r["source_session"] == g and not (rated_only and r.get("is_baseline"))]
        if not te:
            continue
        Xtr, ytr, _ = design(tr)
        Xte, yte, _ = design(te)
        b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
        p = Xte @ b
        # Mean-only yardstick from REAL training rows only, so R2 with and without
        # synthetic augmentation is comparable.
        y_real = np.array([r["rtlx"] for r in rows if r["source_session"] != g])
        e_m, e_0 = yte - p, yte - y_real.mean()
        err_m.extend(e_m)
        err_0.extend(e_0)
        pred.extend(p)
        act.extend(yte)
        per[g] = {"rmse_model": round(float(np.sqrt(np.mean(e_m ** 2))), 2),
                  "rmse_mean_only": round(float(np.sqrt(np.mean(e_0 ** 2))), 2)}
    err_m, err_0 = np.array(err_m), np.array(err_0)
    return {
        "rmse_model": round(float(np.sqrt(np.mean(err_m ** 2))), 2),
        "rmse_mean_only": round(float(np.sqrt(np.mean(err_0 ** 2))), 2),
        "r2_out_of_sample": round(float(1 - (err_m ** 2).sum() / (err_0 ** 2).sum()), 3),
        "pearson_r_pred_vs_actual": round(float(np.corrcoef(pred, act)[0, 1]), 3),
        "by_held_out_source": per,
    }


def transfer(train: list[dict], test: list[dict]) -> dict:
    """Fit on one data type, predict another (e.g. structured n-back -> field)."""
    Xtr, ytr, _ = design(train)
    Xte, yte, _ = design(test)
    b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    pred = Xte @ b
    e_m, e_0 = yte - pred, yte - ytr.mean()
    return {"rmse_model": round(float(np.sqrt(np.mean(e_m ** 2))), 2),
            "rmse_mean_only": round(float(np.sqrt(np.mean(e_0 ** 2))), 2),
            "mean_predicted": round(float(pred.mean()), 1), "mean_actual": round(float(yte.mean()), 1),
            "pearson_r_pred_vs_actual": round(float(np.corrcoef(pred, yte)[0, 1]), 3) if len(yte) > 2 else None,
            "n_windows": len(test), "n_blocks": len({r["block"] for r in test})}


def coef_table(fit: dict) -> dict:
    names = ("intercept",) + FEATURES
    return {
        n: {
            "estimate": round(float(fit["beta"][i]), 4),
            "se": round(float(fit["se"][i]), 4),
            "ci95": [round(float(v), 4) for v in fit["ci"][i]],
            "p": round(float(fit["p"][i]), 4),
            "se_block_clustered": round(float(fit["se_cl"][i]), 4),
            "ci95_block_clustered": [round(float(v), 4) for v in fit["ci_cl"][i]],
            "p_block_clustered": round(float(fit["p_cl"][i]), 4),
        } for i, n in enumerate(names)
    }


def has_meta(p: Path) -> bool:
    return p.is_dir() and (p / "meta.json").exists()


def is_synthetic(p: Path) -> bool:
    return bool(json.loads((p / "meta.json").read_text(encoding="utf-8")).get("synthetic"))


def finite(rows: list[dict]) -> list[dict]:
    return [r for r in rows if all(np.isfinite(r[k]) for k in FEATURES)]


FEEDBACK_ROWS = REPO_ROOT / "data" / "raw" / "feedback" / "load_rows.csv"


def load_feedback_rows() -> list[dict]:
    """Rated live spans from the dashboard (analysis/export_feedback.py). Only the
    live features (hrv20_gsr20) exist for them; other feature sets get NaN and are
    dropped by finite(). Never synthetic (the exporter excludes test sessions)."""
    if not FEEDBACK_ROWS.exists():
        return []
    out = []
    for r in read_rows(FEEDBACK_ROWS):
        if r["synthetic"] == "True":
            continue
        row = {k: r[k] for k in ("session", "source_session", "kind", "environment", "block", "task")}
        row.update(synthetic=False, is_baseline=False, ecg_gate_ok=True, window=int(r["window"]),
                   hrv20_start_utc_ms=int(r["hrv20_start_utc_ms"]), rtlx=float(r["rtlx"]),
                   d_rmssd20_ms=float(r["d_rmssd20_ms"]), d_phasic_auc20=float(r["d_phasic_auc20"]))
        for k in ("rmssd_ms", "phasic_auc", "rmssd20_ms", "phasic_auc20", "rr_range_ms", "gsr_range",
                  "d_rmssd_ms", "d_phasic_auc", "hr20_bpm", "d_hr20_bpm"):
            row[k] = float("nan")
        out.append(row)
    return out


TERM_LABELS = {"d_rmssd20_ms": "ΔRMSSD20 (ms)", "d_phasic_auc20": "ΔphasicAUC20", "d_rmssd_ms": "ΔRMSSD (ms)",
               "d_phasic_auc": "ΔphasicAUC", "d_hr20_bpm": "ΔHR20 (bpm)", "rr_range_ms": "RR range (ms)",
               "gsr_range": "phasic GSR range"}


def equation(est: dict) -> str:
    """'23.63 + 0.126 × ΔRMSSD20 (ms) + 6.227 × ΔphasicAUC20' from {term: coefficient}."""
    s = f"{est['intercept']:.2f}"
    for k, v in est.items():
        if k != "intercept":
            s += f" {'+' if v >= 0 else '−'} {abs(v):.3f} × {TERM_LABELS.get(k, k)}"
    return s


def plot_fit(rows: list[dict], fit: dict, path: Path) -> None:
    """All training rows and the fitted equation itself. With two inputs the equation
    RTLX = b0 + b1*x1 + b2*x2 is a plane, so this is a 3D plot: data points plus the plane."""
    X, y, _ = design(rows)
    est = dict(zip(("intercept",) + FEATURES, fit["beta"]))
    x1, x2 = X[:, 1], X[:, 2]
    g1, g2 = np.meshgrid(np.linspace(x1.min(), x1.max(), 12), np.linspace(x2.min(), x2.max(), 12))
    fig = plt.figure(figsize=(6.5, 5.2))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(g1, g2, fit["beta"][0] + fit["beta"][1] * g1 + fit["beta"][2] * g2,
                    color="#8C8994", alpha=0.35, edgecolor="#5B5960", linewidth=0.3)
    ax.scatter(x1, x2, y, s=16, color="#B6465F", depthshade=False)
    ax.set_xlabel(TERM_LABELS.get(FEATURES[0], FEATURES[0]))
    ax.set_ylabel(TERM_LABELS.get(FEATURES[1], FEATURES[1]))
    ax.set_zlabel("Rated RTLX")
    ax.view_init(elev=18, azim=-58)
    ax.set_title(f"RTLX = {equation(est)}\n(n={len(y)}, R2={fit['r2']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fit_interactive(rows: list[dict], fit: dict, path: Path) -> None:
    """Interactive version of plot_fit (rotate, zoom, hover a point for its values). A
    self-contained HTML file: plotly.js is embedded, so it opens offline and makes no
    requests. Derived personal data -> written to data/processed (gitignored)."""
    import plotly.graph_objects as go
    X, y, _ = design(rows)
    b = fit["beta"]
    est = dict(zip(("intercept",) + FEATURES, b))
    x1, x2 = X[:, 1], X[:, 2]
    g1, g2 = np.meshgrid(np.linspace(x1.min(), x1.max(), 20), np.linspace(x2.min(), x2.max(), 20))
    n1, n2 = (TERM_LABELS.get(f, f) for f in FEATURES)
    fig = go.Figure([
        go.Surface(x=g1, y=g2, z=b[0] + b[1] * g1 + b[2] * g2, name="fitted plane", showscale=False, opacity=0.45,
                   colorscale=[[0, "#8C8994"], [1, "#8C8994"]], hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"),
        go.Scatter3d(x=x1, y=x2, z=y, mode="markers", name="data (20 s spans)",
                     marker={"size": 4, "color": "#B6465F"},
                     customdata=np.c_[X @ b, [r["task"] for r in rows]],
                     hovertemplate=(f"{n1} %{{x:.1f}}<br>{n2} %{{y:.2f}}<br>rated RTLX %{{z:.1f}}"
                                    "<br>predicted %{customdata[0]:.1f}<br>%{customdata[1]}<extra></extra>")),
    ])
    fig.update_layout(title=f"RTLX = {equation(est)}   (n={len(y)}, R²={fit['r2']:.2f})",
                      scene={"xaxis_title": n1, "yaxis_title": n2, "zaxis_title": "Rated RTLX"},
                      margin={"l": 0, "r": 0, "t": 50, "b": 0})
    fig.write_html(path, include_plotlyjs=True, full_html=True)


def main() -> None:
    global FEATURES
    import argparse
    ap = argparse.ArgumentParser(description="Fit the cognitive-load regression.")
    ap.add_argument("--features", choices=sorted(FEATURE_SETS), default="hrv20_gsr20",
                    help="hrv20_gsr20: d_rmssd20_ms + d_phasic_auc20, one row per 20 s span (default); "
                         "range10: 10 s RR range + phasic GSR range, rest = RTLX 0; "
                         "hrv20_gsr: 20 s HRV + 10 s GSR; gsr: d_phasic_auc only; "
                         "hrv_gsr: 10 s d_rmssd_ms + d_phasic_auc (earlier model)")
    ap.add_argument("--no-feedback", action="store_true",
                    help="leave out dashboard feedback rows (data/raw/feedback/load_rows.csv)")
    ap.add_argument("--include-all", action="store_true",
                    help="ignore EXCLUDED_RECORDINGS and train on every field recording")
    # n-back sessions only by default; field recordings + feedback are featurised but used
    # only as the out-of-sample transfer test (structured_to_field_transfer).
    ap.add_argument("--include-field", action="store_true",
                    help="also TRAIN on field recordings + dashboard feedback")
    args = ap.parse_args()
    excluded = {} if args.include_all else EXCLUDED_RECORDINGS
    FEATURES, model_path = FEATURE_SETS[args.features], MODEL_PATHS[args.features]
    print(f"Feature set '{args.features}': RTLX ~ {' + '.join(FEATURES)}\n")

    # --- real structured sessions (never synthetic, even if misplaced here) ---
    session_dirs = sorted(p for p in SESSIONS_DIR.iterdir() if has_meta(p) and not is_synthetic(p))
    structured, qc, refs = [], {}, []
    for sd in session_dirs:
        rows, q, ref = session_features(sd)
        structured += rows
        refs.append(ref)
        qc[sd.name] = q
        print(f"{sd.name}: {q}")

    # --- real field recordings, sectioned into rated 5 min periods ------------
    field = []
    field_dirs = sorted(p for p in CONTINUOUS_DIR.iterdir()
                        if has_meta(p) and (p / "ratings.csv").exists()) if CONTINUOUS_DIR.exists() else []
    for rd in field_dirs:
        if rd.name in excluded:
            print(f"{rd.name} (field): EXCLUDED -- {excluded[rd.name]}")
            continue
        rows, q = field_features(rd, refs)
        field += rows
        qc[rd.name] = q
        print(f"{rd.name} (field): {q}")

    # --- dashboard feedback: rated live spans (analysis/export_feedback.py) ----
    # Treated like field periods: each rating is a block, its live 20 s spans are rows.
    fb_rows = [] if args.no_feedback else load_feedback_rows()
    field += fb_rows
    if fb_rows:
        print(f"feedback: {len(fb_rows)} rows from {len({r['block'] for r in fb_rows})} ratings "
              f"in {len({r['source_session'] for r in fb_rows})} live sessions")

    # --- SYNTHETIC noisy copies: training folds of the comparison only --------
    synthetic = []
    syn_dirs = sorted(p for p in SYNTH_DIR.iterdir() if has_meta(p) and is_synthetic(p)) if SYNTH_DIR.exists() else []
    for sd in syn_dirs:
        synthetic += session_features(sd, plot=False)[0]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = structured + field + synthetic
    with open(OUT_DIR / "features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    if args.features not in BASELINE_AS_ZERO:
        # Delta-from-rest feature sets: rest windows are the reference, not data.
        structured, field, synthetic = ([r for r in rs if not r["is_baseline"]]
                                        for rs in (structured, field, synthetic))
    if args.features in TWENTY_S_ROWS:
        # Both features are per 20 s span: keep one row per (block, span) so
        # pairs aren't counted twice.
        def one_per_span(rows):
            seen, out = set(), []
            for r in rows:
                key = (r["block"], r["hrv20_start_utc_ms"])
                if key not in seen:
                    seen.add(key)
                    out.append(r)
            return out
        structured, field, synthetic = one_per_span(structured), one_per_span(field), one_per_span(synthetic)
    train_field = field if args.include_field else []   # n-back only unless --include-field
    real = finite(structured + train_field)
    real_struct, real_field, syn = finite(structured), finite(field), finite(synthetic)
    dropped = len(structured) + len(train_field) - len(real)
    gate_fail = sum(not r["ecg_gate_ok"] for r in structured + train_field)
    n_blocks = len({r["block"] for r in real})
    n_groups = len({r["source_session"] for r in real})
    if n_blocks < 6 or n_groups < 3:
        sys.exit(f"\nNot fitting: only {n_blocks} usable blocks from {n_groups} recordings.")

    fit = ols(*design(real))
    cv = loso_cv(real)
    cv_rated = loso_cv(real, rated_only=True) if args.features in BASELINE_AS_ZERO else None
    n_zero = sum(r["is_baseline"] for r in real)
    cv_aug = loso_cv(real, extra_train=syn) if syn else None
    fit_aug = ols(*design(real + syn)) if syn else None
    fit_struct = ols(*design(real_struct))
    # Scored on rated field rows only (rest rows at RTLX 0 would flatter it).
    field_rated = [r for r in real_field if not r["is_baseline"]]
    xfer = transfer(real_struct, field_rated) if field_rated else None
    # GSR-only rows aren't dropped when the ECG gate fails (GSR doesn't need
    # ECG), but a failing ECG usually means movement, which also disturbs palm
    # GSR. Sensitivity check: refit without those windows.
    sens = None
    if not any(f.startswith(ECG_FEATURE_PREFIXES) for f in FEATURES):
        quiet = [r for r in real if r["ecg_gate_ok"]]
        f_q, cv_q = ols(*design(quiet)), loso_cv(quiet)
        sens = {"n_windows": f_q["n"], "coefficients": coef_table(f_q), "r2": round(f_q["r2"], 3),
                "loso_cv": {k: cv_q[k] for k in ("rmse_model", "rmse_mean_only", "r2_out_of_sample")}}

    terms = " + ".join(f"b{i + 1}*{f}" for i, f in enumerate(FEATURES))
    model = {
        "model": f"RTLX ~ b0 + {terms} (OLS), fitted on REAL data only",
        "feature_set": args.features,
        "sensitivity_excluding_ecg_gate_failures": sens,
        "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fit_cognitive_load_mlr.py",
        "synthetic": False,
        "training_data": ("n-back sessions + field recordings + dashboard feedback" if args.include_field
                          else "n-back sessions only (field data used only for the transfer test)"),
        "sessions": [sd.name for sd in session_dirs], "field_recordings": [rd.name for rd in field_dirs],
        "n_windows": fit["n"], "n_blocks": fit["n_blocks"],
        "n_windows_structured": len(real_struct),
        "n_windows_field": len(real_field) if args.include_field else 0,
        "n_windows_field_transfer_test_only": 0 if args.include_field else len(real_field),
        "windows_dropped_missing": dropped, "windows_failing_ecg_gate": gate_fail,
        "coefficients": coef_table(fit),
        "fit": {"r2": round(fit["r2"], 3), "r2_adj": round(fit["r2_adj"], 3), "rmse": round(fit["rmse"], 2)},
        "loso_cv": cv,
        "structured_only_coefficients": {k: v["estimate"] for k, v in coef_table(fit_struct).items()},
        "structured_to_field_transfer": xfer,
        "augmented_comparison": None if not syn else {
            "note": ("SYNTHETIC noise-augmented copies added to TRAINING folds only, never from the held-out "
                     "source; test folds are real data only. Not the reported model."),
            "synthetic_sessions": [sd.name for sd in syn_dirs], "n_synthetic_windows": len(syn),
            "loso_cv": cv_aug,
            "point_estimates_real_plus_synthetic": {k: v["estimate"] for k, v in coef_table(fit_aug).items()},
        },
        "baseline_rows_rtlx0": n_zero,
        "excluded_recordings": excluded,
        "feedback": {"source": (str(FEEDBACK_ROWS.relative_to(REPO_ROOT)) if FEEDBACK_ROWS.is_relative_to(REPO_ROOT)
                               else str(FEEDBACK_ROWS)), "used": not args.no_feedback,
                     "rows": len(fb_rows), "ratings": len({r["block"] for r in fb_rows}),
                     "sessions": sorted({r["source_session"] for r in fb_rows})},
        "loso_cv_rated_rows_only": cv_rated,
        "features": {
            "rr_range_ms": "max - min of valid RR intervals (ms) ending in the 10 s window (ECG-gated, >= 5 RR)",
            "gsr_range": "max - min of phasic GSR (session z-units) in the 10 s window",
            "baseline_rows": ("range10 only: rest-baseline windows (n-back baseline phase, field 3 min rest) "
                              "added as rows with RTLX = 0 (assumption: rest = no load; never rated)"),
            "d_rmssd_ms": ("RMSSD (ms) of a 10 s window minus the baseline-rest mean (structured: own session; "
                           "field: most recent same-day structured session)"),
            "d_rmssd20_ms": ("RMSSD (ms) over the 20 s HRV span containing the 10 s window (aligned pairs, "
                             "see hrv_spans) minus the mean of 20 s baseline spans"),
            "d_phasic_auc": "positive-phasic AUC (z-units x s) of a 10 s window minus the same baseline",
            "d_hr20_bpm": ("median heart rate (bpm) from valid, ECG-gated RR intervals over the 20 s span minus "
                           "the mean of the 20 s baseline-span values"),
            "d_phasic_auc20": ("positive-phasic AUC (z-units x s) over the same 20 s span minus the mean of "
                               "20 s baseline spans"),
            "target": ("4-scale RTLX (mental, performance, effort, frustration), 0-100: one per n-back block, "
                       "or one per 5 min field check-in period"),
        },
        "parameters": {
            "window_ms": WINDOW_MS, "min_rr_per_window": MIN_RR_PER_WINDOW, "ecg_quality_gate": True,
            "pt_band_hz": hrv.PT_BAND_HZ, "pt_integration_s": hrv.PT_INTEGRATION_S,
            "rr_limits_ms": [hrv.RR_MIN_MS, hrv.RR_MAX_MS], "rr_max_rel_change": hrv.RR_MAX_REL_CHANGE,
            "gsr_highpass_hz": gsrp.GSR_HIGHPASS_HZ, "gsr_sign_fixed": gsrp.GSR_SIGN,
        },
        "qc": qc,
        "caveats": [
            "Effective n = number of blocks/periods; windows within one share a label.",
            "Single participant; not generalisable.",
            "Field deltas use a same-day session baseline and that session's GSR SD (approximation).",
            ("ECG-gate-failing 10 s windows give no RR (a 20 s HRV span uses its passing half only)."
             if any(f.startswith(ECG_FEATURE_PREFIXES) for f in FEATURES) else
             "GSR-only: ECG-gate failures are kept; see sensitivity_excluding_ecg_gate_failures."),
            "Pico clock ~0.77 s behind laptop: window edges shifted by <1 s.",
        ],
    }
    # Full fit record (CIs, CV, QC) -> analysis/results; the model file keeps only the fitted
    # equation and the coefficients the live system needs.
    details_path = REPO_ROOT / "analysis" / "results" / f"{model_path.stem}_fit.json"
    details_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    est = {n: c["estimate"] for n, c in model["coefficients"].items()}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    fig_stem = OUT_DIR / model_path.stem.replace("cognitive_load_", "cognitive_load_fit_")
    plot_fit(real, fit, fig_stem.with_suffix(".png"))
    plot_fit_interactive(real, fit, fig_stem.with_suffix(".html"))
    model_path.write_text(json.dumps({
        "equation": "RTLX = " + equation(est),
        "trained_on": (f"all {len(session_dirs)} n-back sessions"
                       + (f" + {len(field_dirs)} field recordings" if args.include_field else "")
                       + f": {fit['n']} twenty-second spans from {fit['n_blocks']} blocks"),
        "fitted_utc": model["fitted_utc"],
        "coefficients": est,
        "details": str(details_path.relative_to(REPO_ROOT)),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nTraining: {model['training_data']}")
    print(f"REAL rows: {fit['n']} windows ({len(real_struct)} structured, "
          f"{len(real_field) if args.include_field else 0} field) from "
          f"{fit['n_blocks']} blocks; {dropped} windows dropped ({gate_fail} failed the ECG gate)")
    print(f"{'term':<14}{'estimate':>10}{'95% CI (block-clustered)':>28}{'p (cl.)':>9}")
    for n, c in model["coefficients"].items():
        print(f"{n:<14}{c['estimate']:>10.3f}{str(c['ci95_block_clustered']):>28}{c['p_block_clustered']:>9.3f}")
    print(f"In-sample R2 {fit['r2']:.3f}, RMSE {fit['rmse']:.2f}")
    if cv_rated:
        print(f"Rest rows at RTLX 0: {n_zero}. LOSO scored on RATED rows only: RMSE {cv_rated['rmse_model']} vs "
              f"mean-only {cv_rated['rmse_mean_only']}, R2 {cv_rated['r2_out_of_sample']}, "
              f"r {cv_rated['pearson_r_pred_vs_actual']}")
    print(f"LOSO (real only):        RMSE {cv['rmse_model']} vs mean-only {cv['rmse_mean_only']}, "
          f"out-of-sample R2 {cv['r2_out_of_sample']}")
    if cv_aug:
        print(f"LOSO (+SYNTHETIC train): RMSE {cv_aug['rmse_model']} vs mean-only {cv_aug['rmse_mean_only']}, "
              f"out-of-sample R2 {cv_aug['r2_out_of_sample']}  [{len(syn)} synthetic windows]")
    if xfer:
        print(f"Structured -> field:     RMSE {xfer['rmse_model']} vs mean-only {xfer['rmse_mean_only']}; "
              f"mean predicted {xfer['mean_predicted']} vs actual {xfer['mean_actual']}, "
              f"r {xfer['pearson_r_pred_vs_actual']}")
    if sens:
        f0 = FEATURES[0]
        c = sens["coefficients"][f0]
        print(f"Sensitivity, ECG-gate failures removed ({sens['n_windows']} windows): {f0} "
              f"{c['estimate']:.3f} {c['ci95_block_clustered']} p {c['p_block_clustered']:.3f}; "
              f"LOSO RMSE {sens['loso_cv']['rmse_model']} vs {sens['loso_cv']['rmse_mean_only']}, "
              f"R2 {sens['loso_cv']['r2_out_of_sample']}")
    print(f"Saved {model_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
