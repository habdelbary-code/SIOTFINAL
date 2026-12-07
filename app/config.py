"""Settings for the live system; credentials come from environment variables or the gitignored .env file."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal KEY=VALUE loader (no new dependency). Real environment variables
    win over the file, so a value can be overridden per run."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        raise RuntimeError(f"{name} is not set: copy env.example to .env and fill it in")
    return v


# --- MQTT (HiveMQ CE, TLS on 8883, mutual TLS: client certificate required) ---
MQTT_HOST = env("MQTT_HOST", "localhost")          # must match a SAN in server.crt
MQTT_PORT = int(env("MQTT_PORT", "8883"))
TLS_DIR = REPO_ROOT / "hivemq" / "tls"              # gitignored
MQTT_CA_CERT = env("MQTT_CA_CERT", str(TLS_DIR / "ca.crt"))
MQTT_CLIENT_CERT = env("MQTT_CLIENT_CERT", str(TLS_DIR / "clients" / "laptop.crt"))
MQTT_CLIENT_KEY = env("MQTT_CLIENT_KEY", str(TLS_DIR / "clients" / "laptop.key"))
TOPIC_ECG, TOPIC_GSR = "pico/ecg", "pico/gsr"       # as published by MicropicoProject/main.py

# --- QuestDB (bound to 127.0.0.1 in docker-compose.yml) ---
QDB_HOST = env("QUESTDB_HOST", "127.0.0.1")
QDB_HTTP_PORT = int(env("QUESTDB_HTTP_PORT", "9000"))   # ILP over HTTP (raw sample ingest)
QDB_PG_PORT = int(env("QUESTDB_PG_PORT", "8812"))       # Postgres wire (queries, low-rate inserts)
QDB_PG_DB = "qdb"

# Table names (distinct from the older ecg_raw/gsr_raw tables, which are left untouched).
T_ECG, T_GSR = "ecg_samples", "gsr_samples"
T_EVENTS, T_BASELINES, T_PRED = "session_events", "session_baselines", "predictions"
T_FEEDBACK = "feedback"                             # "does this match how you feel?" answers
T_ACTUATION = "actuation_events"                     # soft actuation: fatigue alerts, dismissals

# --- Session timing ---
BASELINE_S = 180            # 3 min rest baseline, same as continuous_recorder.py [CL25]
PREDICT_EVERY_S = 10        # one prediction per 10 s, matching the 10 s feature grid
SPAN_S = 20                 # 20 s ECG/GSR span = the model's feature length (hrv20_gsr20)
INGEST_LAG_S = 3            # wait for late MQTT batches (Pico batches + ~0.8 s clock offset)
ECG_CONTEXT_S = 60          # ECG history given to Pan-Tompkins (2 s learning + stable thresholds)

# --- Models (fitted coefficients; never copied into code) ---
# Linear mixed-effects model, population (new-user) version: MAUS + 10 n-back sessions,
# analysis/fit_cognitive_load_lme.py. Previous live model:
# cognitive_load_hrv20_gsr20_mlr.json (own-data-only OLS), same two inputs.
LOAD_MODEL_PATH = REPO_ROOT / "models" / "cognitive_load_lme.json"
FATIGUE_MODEL_PATH = REPO_ROOT / "models" / "fatigue_lr.json"

# --- Dashboard ---
# Local only: the host is fixed; DASH_PORT can change, e.g. to run beside
# the n-back recorder (also on 8050).
DASH_HOST, DASH_PORT = "127.0.0.1", int(env("DASH_PORT", "8050"))
USER_NAME = env("DASH_USER_NAME", "Hana")           # welcome line; set DASH_USER_NAME= in .env to change/blank
# Shown cognitive load = mean of the readings in the last LOAD_SMOOTH_MIN minutes (causal), so
# one noisy 10 s reading can't swing the number. 3 min had the lowest error on the field
# recordings (RMSE 22.93 vs 23.43 unsmoothed; 2 and 5 min practically tied):
# analysis/improve_load_model.py Step 2c.
LOAD_SMOOTH_MIN = 3.0

# --- Soft actuation (app/actuation/soft_actuation.py) ---
# Fatigue above the threshold while recording -> chime on the laptop + dashboard alert.
FATIGUE_ALERT_THRESHOLD = float(env("FATIGUE_ALERT_THRESHOLD", "70"))   # 0-100, shown (calibrated) fatigue
ALERT_REPEAT_MIN = float(env("ALERT_REPEAT_MIN", "10"))    # remind again after this long (engineering choice)
ACTUATION_SOUND = env("ACTUATION_SOUND", "1") != "0"       # set ACTUATION_SOUND=0 in .env to mute

# --- Break timing: 2D lookup table (fatigue x cognitive load), app/processing/break_logic.py ---
# Row = fatigue at the START of the work block
# (0-100), matched to the row at or below it (e.g. 37 -> row 30). Values = minutes of study
# before the next break for low / moderate / high cognitive load, then the break length (min).
# 0 minutes = the break is due as soon as the block starts.
BREAK_LOAD_LOW_BELOW = 20.0       # low load: < 20
BREAK_LOAD_HIGH_ABOVE = 50.0      # high load: > 50; moderate: 20-50 inclusive
BREAK_TABLE = {
    #     low  moderate  high  break length
    0:   (50,  45,       40,   5),
    10:  (45,  40,       35,   5),
    20:  (40,  35,       30,   5),
    30:  (35,  30,       25,   10),
    40:  (30,  25,       20,   10),
    50:  (25,  20,       15,   10),
    60:  (20,  15,       10,   15),
    70:  (15,  10,       5,    15),
    80:  (10,  5,        0,    20),
    90:  (5,   0,        0,    20),
    100: (0,   0,        0,    30),
}
