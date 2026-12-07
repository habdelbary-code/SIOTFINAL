"""KPI check of access control: MQTT without a client certificate and QuestDB without credentials must be refused.

Run: python analysis/kpi/access_check.py --out /path/outside/repo/kpi7_access.json
"""

from __future__ import annotations

import argparse
import base64
import json
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from app import config  # noqa: E402

WAIT_S = 6


def mqtt_try(with_cert: bool) -> str:
    done, result = threading.Event(), {"r": "no CONNACK within %d s" % WAIT_S}

    def on_connect(c, u, flags, rc, props=None):
        result["r"] = f"CONNACK: {rc}"
        done.set()

    def on_disconnect(c, u, flags, rc, props=None):
        if not done.is_set():
            result["r"] = f"connection dropped before CONNACK ({rc})"
            done.set()

    c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                    client_id=f"kpi7_{'cert' if with_cert else 'nocert'}_{int(time.time())}")
    kw = {"certfile": config.MQTT_CLIENT_CERT, "keyfile": config.MQTT_CLIENT_KEY} if with_cert else {}
    c.tls_set(ca_certs=config.MQTT_CA_CERT, cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT, **kw)
    c.on_connect, c.on_disconnect = on_connect, on_disconnect
    try:
        c.connect(config.MQTT_HOST, config.MQTT_PORT, keepalive=10)
        c.loop_start()
        done.wait(WAIT_S)
    except (ssl.SSLError, OSError) as e:
        result["r"] = f"TLS/socket error before CONNACK: {type(e).__name__}: {str(e)[:120]}"
    finally:
        try:
            c.loop_stop()
            c.disconnect()
        except Exception:
            pass
    return result["r"]


def http_status(auth: bool) -> int | str:
    url = f"http://{config.QDB_HOST}:{config.QDB_HTTP_PORT}/exec?query=" + urllib.parse.quote("SELECT 1")
    req = urllib.request.Request(url)
    if auth:
        tok = base64.b64encode(f"{config.env('QDB_HTTP_USER')}:{config.env('QDB_HTTP_PASSWORD')}".encode()).decode()
        req.add_header("Authorization", "Basic " + tok)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:
        return f"error: {type(e).__name__}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "mqtt_no_cert": mqtt_try(False), "mqtt_laptop_cert": mqtt_try(True),
           "questdb_no_credentials_http": http_status(False),
           "questdb_with_credentials_http": http_status(True)}
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
