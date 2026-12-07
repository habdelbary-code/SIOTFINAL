"""Bridge the Pico's ECG/GSR MQTT batches (mutual TLS) into QuestDB.

Run: python -m app.acquisition.mqtt_bridge
"""

from __future__ import annotations

import json
import logging
import signal
import ssl
import threading
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt
from questdb import Sender, TimestampNanos   # questdb>=6: top-level import (ingress is deprecated)

from app import config
from app import session_state as ss
from app.storage import questdb as db

log = logging.getLogger("mqtt_bridge")
STATE_REFRESH_S = 0.5
TABLES = {config.TOPIC_ECG: config.T_ECG, config.TOPIC_GSR: config.T_GSR}
ARCHIVE_DIR = config.REPO_ROOT / "data" / "raw_sessions"


class Bridge:
    def __init__(self, sender: Sender):
        self.sender = sender
        self.status = ss.Status()
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.stored = self.dropped = self.rejected = 0
        self.locks: dict[str, str] = {}             # session_id -> accepted device (this process)
        self.reported: set[tuple[str, str]] = set()  # (session_id, device) rejections already recorded
        self.archive = None
        self.archive_sid = None

    # --- session state (background thread) ---------------------------------
    def refresh_state(self) -> None:
        while not self.stop_evt.is_set():
            try:
                st = ss.status(db.fetch_events(), int(time.time() * 1000), config.BASELINE_S)
                with self.lock:
                    if st.state != self.status.state or st.session_id != self.status.session_id:
                        log.info("session %s -> %s", st.session_id, st.state)
                    self.status = st
            except Exception as e:
                log.warning("could not read session state (%s); keeping the last known one", e)
            self.stop_evt.wait(STATE_REFRESH_S)

    def _archive(self, sid: str, topic: str, payload: dict) -> None:
        if self.archive_sid != sid:
            if self.archive:
                self.archive.close()
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            self.archive = open(ARCHIVE_DIR / f"session_{sid}.jsonl", "a", encoding="utf-8")
            self.archive_sid = sid
        self.archive.write(json.dumps({"received_utc_ms": int(time.time() * 1000), "topic": topic,
                                       "payload": payload}) + "\n")

    def _event(self, sid: str, event: str, device: str) -> None:
        try:
            db.insert_event(int(time.time() * 1000), sid, event, ss.device_detail(device))
        except Exception as e:   # the in-memory lock still applies for this process
            log.warning("could not record %s for %s: %s", event, device, e)

    def accept_device(self, st: ss.Status, device: str) -> bool:
        """True if this session takes samples from `device`. The first device to send
        data in a session is locked in (recorded in QuestDB); others are dropped and
        reported once per session. paho delivers messages on one thread, so 'first'
        is well defined."""
        sid = st.session_id
        locked = st.device or self.locks.get(sid)   # persisted lock first (survives restarts)
        if locked is None:
            self.locks[sid] = locked = device
            self._event(sid, ss.DEVICE_LOCK, device)
            log.info("session %s locked to device %s", sid, device)
        if device == locked:
            return True
        if (sid, device) not in self.reported and device not in st.rejected_devices:
            self.reported.add((sid, device))
            self._event(sid, ss.DEVICE_REJECTED, device)
            log.warning("session %s: ignoring data from %s (session is locked to %s)", sid, device, locked)
        return False

    # --- MQTT callbacks (paho network thread) ----------------------------------
    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            log.info("connected to %s:%s (mutual TLS)", config.MQTT_HOST, config.MQTT_PORT)
            for topic in TABLES:
                client.subscribe(topic, qos=0)
        else:
            log.error("MQTT connect refused: %s", reason_code)

    def on_disconnect(self, client, userdata, flags, reason_code, properties=None):
        log.warning("MQTT disconnected (%s); paho will reconnect", reason_code)

    def on_message(self, client, userdata, msg):
        try:
            p = json.loads(msg.payload.decode())
            samples, t0, dt = p["samples"], int(p["t0_utc_ms"]), int(p["dt_ms"])
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            log.warning("[%s] unparseable payload dropped: %s", msg.topic, e)
            return
        with self.lock:
            st = self.status
        if st.state not in ss.STORE_STATES:
            self.dropped += len(samples)
            return
        table, device = TABLES[msg.topic], str(p.get("device", "unknown"))
        if not self.accept_device(st, device):
            self.rejected += len(samples)
            return
        try:
            for i, v in enumerate(samples):
                self.sender.row(table, symbols={"session_id": st.session_id, "device": device},
                                columns={"value": int(v)}, at=TimestampNanos((t0 + i * dt) * 1_000_000))
            self.stored += len(samples)
            self._archive(st.session_id, msg.topic, p)
        except Exception as e:   # QuestDB down: log; the archive keeps a copy when it can
            log.warning("QuestDB write failed: %s", e)


def mqtt_client(bridge: Bridge) -> mqtt.Client:
    c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="laptop_mqtt_bridge")
    # Mutual TLS: verify the broker against the project CA AND present our own
    # client certificate (hivemq config.xml: client-authentication-mode REQUIRED).
    c.tls_set(ca_certs=config.MQTT_CA_CERT, certfile=config.MQTT_CLIENT_CERT, keyfile=config.MQTT_CLIENT_KEY,
              cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    c.on_connect, c.on_disconnect, c.on_message = bridge.on_connect, bridge.on_disconnect, bridge.on_message
    c.reconnect_delay_set(min_delay=1, max_delay=30)
    return c


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    db.setup_tables()
    # auto_flush_interval: rows are sent at least every second, so the predictor
    # (which reads with INGEST_LAG_S = 3 s delay) always sees complete spans.
    with Sender.from_conf(db.ilp_conf() + "auto_flush_interval=1000;") as sender:
        bridge = Bridge(sender)
        threading.Thread(target=bridge.refresh_state, daemon=True).start()
        client = mqtt_client(bridge)
        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        client.connect_async(config.MQTT_HOST, config.MQTT_PORT, keepalive=60)
        client.loop_start()
        try:
            while not stop.wait(30):
                log.info("stored %d samples, dropped %d (not in baseline/recording), rejected %d "
                         "(other device) [%s]", bridge.stored, bridge.dropped, bridge.rejected,
                         datetime.now(timezone.utc).strftime("%H:%M:%SZ"))
        finally:
            client.loop_stop()
            client.disconnect()
            bridge.stop_evt.set()
            sender.flush()
            if bridge.archive:
                bridge.archive.close()
            log.info("stopped cleanly")


if __name__ == "__main__":
    main()
