"""Live GSR viewer for testing electrode placement.

Run: python app/tools/gsr_live_plot.py
"""

import argparse
import json
import ssl
import threading
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import paho.mqtt.client as mqtt
from matplotlib.animation import FuncAnimation

# Pico ADC full-scale. read_u16() scales the 12-bit ADC to 0-65535; the ADC
# reference on the Pico 2 W is the 3.3 V rail (general knowledge, not
# verified against the RP2350 datasheet -- measure ADC_VREF if precision
# matters). Volts are shown only to make the trace readable; counts would
# work just as well for comparing placements.
ADC_FULL_SCALE_COUNTS = 65535
ADC_VREF_V = 3.3

GSR_TOPIC = "pico/gsr"


def counts_to_volts(counts: int) -> float:
    """Raw Pico read_u16 count -> volts at the ADC pin."""
    return counts * ADC_VREF_V / ADC_FULL_SCALE_COUNTS


class GsrBuffer:
    """Thread-safe rolling buffer. The MQTT network thread writes into it;
    matplotlib's animation (main thread) reads from it."""

    def __init__(self, window_s: float, fs_hz: float = 10.0):
        # Size the deque generously (2x) so a change in Pico sample rate
        # doesn't silently truncate the window; old points are trimmed by
        # time in snapshot() anyway.
        maxlen = int(window_s * fs_hz * 2) + 1
        self.t_ms = deque(maxlen=maxlen)
        self.v = deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.batches = 0

    def add_batch(self, t0_utc_ms: int, dt_ms: int, samples: list) -> None:
        with self.lock:
            for i, c in enumerate(samples):
                self.t_ms.append(t0_utc_ms + i * dt_ms)
                self.v.append(counts_to_volts(c))
            self.batches += 1

    def snapshot(self):
        with self.lock:
            return list(self.t_ms), list(self.v), self.batches


def make_mqtt_client(buf: GsrBuffer, host: str, port: int, ca: str) -> mqtt.Client:
    def on_connect(client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            print(f"Connected to {host}:{port} (TLS), subscribing to {GSR_TOPIC}")
            client.subscribe(GSR_TOPIC, qos=0)
        else:
            print(f"MQTT connect failed: {reason_code}")

    def on_message(client, userdata, msg):
        try:
            p = json.loads(msg.payload.decode())
            buf.add_batch(int(p["t0_utc_ms"]), int(p["dt_ms"]), p["samples"])
        except (ValueError, KeyError, TypeError) as e:
            # Malformed message: skip it rather than kill the viewer. Don't
            # echo the payload -- it's biometric data.
            print(f"Skipped unparseable message on {msg.topic}: {e}")

    def on_disconnect(client, userdata, flags, reason_code, properties=None):
        print(f"Disconnected ({reason_code}); paho will retry")

    # Distinct client ID: MQTT brokers drop an existing session when a new
    # client connects with the same ID, so reusing "laptop_mqtt_bridge" would
    # kick the recorder offline if both run together.
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="laptop_gsr_live_plot",
    )
    # Mutual TLS: present the laptop client certificate if present.
    cdir = Path(__file__).resolve().parents[2] / "hivemq" / "tls" / "clients"
    cert, key = cdir / "laptop.crt", cdir / "laptop.key"
    have = cert.exists() and key.exists()
    client.tls_set(ca_certs=ca, certfile=str(cert) if have else None, keyfile=str(key) if have else None,
                   cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    return client


def main() -> None:
    ap = argparse.ArgumentParser(description="Live GSR plot for electrode placement tests.")
    # Host must match a SAN in hivemq/tls/server.crt (localhost is one) --
    # see the TLS note in app/acquisition/mqtt_bridge.py.
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8883)
    ap.add_argument("--ca", default="hivemq/tls/ca.crt", help="CA cert (run from repo root)")
    ap.add_argument("--window", type=float, default=60.0, help="seconds shown on screen")
    args = ap.parse_args()

    buf = GsrBuffer(args.window)
    client = make_mqtt_client(buf, args.host, args.port, args.ca)
    print(f"Connecting to {args.host}:{args.port} ...")
    client.connect_async(args.host, args.port, keepalive=60)
    client.loop_start()  # network I/O on a background thread

    fig, ax = plt.subplots(figsize=(10, 4))
    (line,) = ax.plot([], [], lw=1.2)
    ax.set_xlabel("time (s, relative to newest sample)")
    ax.set_ylabel("GSR at ADC pin (V)")
    title = ax.set_title("Waiting for data on pico/gsr ...")
    ax.grid(alpha=0.3)

    markers_ms: list[int] = []  # Pico-clock times of SPACE presses

    def on_key(event):
        if event.key == " ":
            t, _, _ = buf.snapshot()
            if t:
                # Stamp markers on the Pico's time axis (latest sample) so they
                # line up with the data. Off by up to one batch (~1 s) because
                # GSR arrives in 1 s batches -- fine for a visual check.
                markers_ms.append(t[-1])
                print(f"Marker {len(markers_ms)} placed")

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        t, v, n_batches = buf.snapshot()
        if not t:
            return (line,)
        newest = t[-1]
        # Trim by time, and plot relative to newest so the x-axis reads
        # "seconds ago".
        start = newest - args.window * 1000
        xs = [(ti - newest) / 1000 for ti, _ in zip(t, v) if ti >= start]
        ys = [vi for ti, vi in zip(t, v) if ti >= start]
        line.set_data(xs, ys)
        ax.set_xlim(-args.window, 0)
        lo, hi = min(ys), max(ys)
        pad = max((hi - lo) * 0.1, 0.005)  # avoid a zero-height axis on a flat trace
        ax.set_ylim(lo - pad, hi + pad)

        # Redraw markers that are still on screen.
        for ln in ax.lines[1:]:
            ln.remove()
        for m in markers_ms:
            if m >= start:
                ax.axvline((m - newest) / 1000, color="tab:red", ls="--", lw=1)

        title.set_text(f"GSR live  |  latest {ys[-1]:.3f} V  |  batches {n_batches}  "
                       f"|  SPACE = mark stimulus")
        return (line,)

    # 250 ms refresh: data only arrives once per second, so faster is wasted CPU.
    _anim = FuncAnimation(fig, update, interval=250, cache_frame_data=False)
    try:
        plt.show()
    finally:
        client.loop_stop()
        client.disconnect()
        print("Stopped.")


if __name__ == "__main__":
    main()
