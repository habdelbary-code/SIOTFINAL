"""KPI test: log end-to-end latency (Pico -> broker -> laptop) per MQTT batch.

Run: python analysis/kpi/latency_logger.py --out /path/outside/repo/latency.csv   (Ctrl-C to stop)
"""

from __future__ import annotations

import argparse
import csv
import json
import ssl
import sys
import time
from pathlib import Path

import paho.mqtt.client as mqtt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from app import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if REPO_ROOT in args.out.resolve().parents:
        raise SystemExit("--out must be outside the repository")
    new = not args.out.exists()
    f = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["recv_utc_ms", "stream", "device", "t0_utc_ms", "n", "dt_ms"])

    def on_connect(c, userdata, flags, rc, properties=None):
        print(f"connected ({rc}); subscribing", flush=True)
        c.subscribe([(config.TOPIC_ECG, 0), (config.TOPIC_GSR, 0)])

    def on_message(c, userdata, msg):
        recv = time.time() * 1000.0
        try:
            p = json.loads(msg.payload.decode())
            w.writerow([round(recv, 1), p.get("channel", msg.topic), p.get("device", ""),
                        int(p["t0_utc_ms"]), len(p["samples"]), int(p["dt_ms"])])
        except Exception as e:  # malformed: skip, never store payload
            print("skipped message:", type(e).__name__, flush=True)

    c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="laptop_latency_probe")
    c.tls_set(ca_certs=config.MQTT_CA_CERT, certfile=config.MQTT_CLIENT_CERT, keyfile=config.MQTT_CLIENT_KEY,
              cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    c.on_connect, c.on_message = on_connect, on_message
    c.connect(config.MQTT_HOST, config.MQTT_PORT)
    print(f"Logging batch timing -> {args.out} (Ctrl-C to stop)", flush=True)
    try:
        c.loop_forever()
    except KeyboardInterrupt:
        pass
    finally:
        f.close()


if __name__ == "__main__":
    main()
