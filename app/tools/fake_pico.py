"""Synthetic stand-in for the Pico 2 W, for testing the whole live system without hardware.

Run: python -m app.tools.fake_pico   (options: --level high, --artefact-every 90)
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import ssl
import time
from collections import deque

import numpy as np
import paho.mqtt.client as mqtt

from app import config

DEVICE = "fake_pico_SYNTHETIC"
ECG_FS, ECG_DT_MS, ECG_BATCH = 250, 4, 50       # MicropicoProject/main.py: 250 Hz, 200 ms batches
GSR_FS, GSR_DT_MS, GSR_BATCH = 10, 100, 10      # 10 Hz, 1 s batches
CLIENT_CERT = config.TLS_DIR / "clients" / "pico01.crt"
CLIENT_KEY = config.TLS_DIR / "clients" / "pico01.key"

# level: (mean RR ms, target RMSSD ms, SCRs per minute) -- SYNTHETIC test values
LEVELS = {"rest": (850, 55, 1.0), "low": (800, 45, 2.0), "medium": (750, 34, 4.0), "high": (700, 22, 7.0)}
CYCLE = [("rest", 240), ("low", 120), ("high", 120), ("medium", 120)]   # then repeats from "low"


class Scenario:
    def __init__(self, fixed: str | None, t0_s: float | None = None):
        self.fixed = fixed
        self.t0 = time.time() if t0_s is None else t0_s

    def level(self, t_s: float) -> str:
        if self.fixed:
            return self.fixed
        el = t_s - self.t0
        if el < CYCLE[0][1]:
            return CYCLE[0][0]
        el -= CYCLE[0][1]
        loop = CYCLE[1:]
        el %= sum(d for _, d in loop)
        for name, d in loop:
            if el < d:
                return name
            el -= d
        return loop[-1][0]


class EcgGen:
    """Streaming ECG: beats are scheduled ahead, waveform summed per sample."""

    def __init__(self, scen: Scenario, rng: np.random.Generator, t0_s: float | None = None):
        self.scen, self.rng = scen, rng
        self.beats: deque[float] = deque()
        self.next_beat = (time.time() if t0_s is None else t0_s) + 0.5

    def _schedule(self, until_s: float) -> None:
        while self.next_beat < until_s:
            self.beats.append(self.next_beat)
            rr_mean, rmssd, _ = LEVELS[self.scen.level(self.next_beat)]
            rr = rr_mean + (rmssd / math.sqrt(2)) * self.rng.standard_normal()
            self.next_beat += float(np.clip(rr, 400, 1500)) / 1000

    def samples(self, t_s: np.ndarray, artefact: np.ndarray) -> list[int]:
        self._schedule(t_s[-1] + 1.0)
        while self.beats and self.beats[0] < t_s[0] - 1.0:
            self.beats.popleft()
        x = np.zeros_like(t_s)
        for b in self.beats:
            d = t_s - b
            x += (0.12 * np.exp(-((d + 0.16) / 0.025) ** 2)         # P wave
                  + np.exp(-(d / 0.012) ** 2)                        # R
                  - 0.15 * np.exp(-((d - 0.03) / 0.01) ** 2)         # S
                  + 0.3 * np.exp(-((d - 0.25) / 0.05) ** 2))         # T wave
        x += 0.3 * np.sin(2 * np.pi * 0.3 * t_s) + 0.03 * self.rng.standard_normal(len(t_s))
        adc = 32768 + 4000 * x
        # electrode-off: AD8232 output rails / floats -> large random swings
        adc[artefact] = self.rng.integers(0, 65536, artefact.sum())   # full-range swings, hits the rails
        return np.clip(np.round(adc), 0, 65535).astype(int).tolist()


class GsrGen:
    def __init__(self, scen: Scenario, rng: np.random.Generator, t0_s: float | None = None):
        self.scen, self.rng = scen, rng
        self.onsets: list[float] = []
        self.next_onset = (time.time() if t0_s is None else t0_s) + 5

    def samples(self, t_s: np.ndarray) -> list[int]:
        while self.next_onset < t_s[-1]:
            self.onsets.append(self.next_onset)
            rate = LEVELS[self.scen.level(self.next_onset)][2] / 60          # per second
            self.next_onset += float(self.rng.exponential(1 / rate))
        self.onsets = [o for o in self.onsets if o > t_s[0] - 60]
        scr = np.zeros_like(t_s)
        for o in self.onsets:
            d = np.clip(t_s - o, 0, None)
            scr += d * np.exp(-d / 2.0)                                      # peaks ~2 s after onset
        tonic = 200 * np.sin(2 * np.pi * t_s / 900)                          # 15 min drift
        adc = 30000 - tonic - 400 * scr + 15 * self.rng.standard_normal(len(t_s))
        return np.clip(np.round(adc), 0, 65535).astype(int).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description="SYNTHETIC Pico publisher for end-to-end tests.")
    ap.add_argument("--level", choices=sorted(LEVELS), help="hold one load level instead of cycling")
    ap.add_argument("--artefact-every", type=float, default=0, help="seconds between 6 s electrode-off bursts (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scen = Scenario(args.level)
    ecg, gsr = EcgGen(scen, rng), GsrGen(scen, rng)

    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="fake_pico_SYNTHETIC")
    client.tls_set(ca_certs=config.MQTT_CA_CERT, certfile=str(CLIENT_CERT), keyfile=str(CLIENT_KEY),
                   cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    client.on_connect = lambda c, u, f, rc, p=None: print(f"MQTT connect: {rc} (mutual TLS as pico01)")
    client.on_disconnect = lambda c, u, f, rc, p=None: print(f"MQTT disconnected: {rc}; retrying")
    client.reconnect_delay_set(1, 10)
    client.connect_async(config.MQTT_HOST, config.MQTT_PORT, keepalive=30)
    client.loop_start()

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    start_ms = (int(time.time() * 1000) // 1000 + 1) * 1000     # align to a whole second
    ecg_next, gsr_next, last_level, sent = start_ms, start_ms, None, 0
    print(f"Publishing SYNTHETIC ECG/GSR as '{DEVICE}' to {config.MQTT_HOST}:{config.MQTT_PORT}. Ctrl-C to stop.")
    while running:
        now = int(time.time() * 1000)
        # ECG batch due when its last sample time has passed (like the Pico's 200 ms batches)
        while ecg_next + ECG_BATCH * ECG_DT_MS <= now:
            t_ms = ecg_next + ECG_DT_MS * np.arange(ECG_BATCH)
            t_s = t_ms / 1000
            art = np.zeros(len(t_s), bool)
            if args.artefact_every:
                art = ((t_s - start_ms / 1000) % args.artefact_every) > args.artefact_every - 6
            payload = {"device": DEVICE, "channel": "ecg", "t0_utc_ms": int(ecg_next), "dt_ms": ECG_DT_MS,
                       "samples": ecg.samples(t_s, art)}
            client.publish(config.TOPIC_ECG, json.dumps(payload))
            ecg_next += ECG_BATCH * ECG_DT_MS
            sent += 1
        while gsr_next + GSR_BATCH * GSR_DT_MS <= now:
            t_s = (gsr_next + GSR_DT_MS * np.arange(GSR_BATCH)) / 1000
            payload = {"device": DEVICE, "channel": "gsr", "t0_utc_ms": int(gsr_next), "dt_ms": GSR_DT_MS,
                       "samples": gsr.samples(t_s)}
            client.publish(config.TOPIC_GSR, json.dumps(payload))
            gsr_next += GSR_BATCH * GSR_DT_MS
        lvl = scen.level(time.time())
        if lvl != last_level:
            rr, rmssd, scr = LEVELS[lvl]
            print(f"[{time.strftime('%H:%M:%S')}] SYNTHETIC level '{lvl}': HR ~{60000 / rr:.0f} bpm, "
                  f"RMSSD ~{rmssd} ms, ~{scr:g} SCR/min")
            last_level = lvl
        time.sleep(0.02)
    client.loop_stop()
    client.disconnect()
    print(f"Stopped after {sent} ECG batches.")


if __name__ == "__main__":
    main()
