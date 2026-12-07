"""Pico 2 W firmware: sample ECG and GSR, timestamp in UTC and publish to HiveMQ over MQTT with TLS."""

import network, time, ntptime, ssl, json
from machine import ADC
from umqtt.simple import MQTTClient
import secrets

# ----------------------------------------------------------------------
# Sampling configuration
# ----------------------------------------------------------------------
# ECG needs >= ~200 Hz for Pan-Tompkins QRS detection to work reliably
# downstream (steep QRS slopes get aliased/smeared out below that).
ECG_SAMPLE_RATE_HZ = 250
ECG_SAMPLE_INTERVAL_MS = round(1000 / ECG_SAMPLE_RATE_HZ)
ECG_BATCH_MS = 200          # publish every 200 ms -> ~50 samples/batch

# GSR (skin conductance) changes slowly -- tens of Hz is already generous.
GSR_SAMPLE_RATE_HZ = 10
GSR_SAMPLE_INTERVAL_MS = round(1000 / GSR_SAMPLE_RATE_HZ)
GSR_BATCH_MS = 1000         # publish every 1 s -> ~10 samples/batch

# Seconds between 2000-01-01 and 1970-01-01. MicroPython's epoch is
# port/version-specific: some builds count from 2000, others (including the
# firmware on this Pico, verified from recorded data 2026-11-15) from 1970.
# Detect it at runtime instead of assuming, so a firmware update can't
# silently reintroduce a 30-year offset.
_Y2K_MINUS_UNIX_S = 946684800
EPOCH_OFFSET_SECONDS = _Y2K_MINUS_UNIX_S if time.gmtime(0)[0] == 2000 else 0

# UTC <-> ticks_ms anchor, set once by anchor_clock() after NTP sync.
_anchor_utc_ms = 0
_anchor_ticks = 0


def anchor_clock():
    """Pin a millisecond UTC time to the ticks_ms counter.

    time.time() only has 1 s resolution, so it can't stamp a 4 ms ECG grid.
    Wait for the RTC's second to roll over (at most 1 s, startup only); at
    that instant UTC is exactly a whole second, so pairing it with
    ticks_ms() gives a ms-resolution reference. Requires sync_time() first.
    """
    global _anchor_utc_ms, _anchor_ticks
    s = time.time()
    while time.time() == s:
        pass
    _anchor_ticks = time.ticks_ms()
    _anchor_utc_ms = (s + 1 + EPOCH_OFFSET_SECONDS) * 1000


def utc_ms_at(ticks):
    """UTC Unix-epoch ms for a ticks_ms() value. ticks_diff is wrap-safe
    within ~6 days of the anchor -- far longer than a session."""
    return _anchor_utc_ms + time.ticks_diff(ticks, _anchor_ticks)


# ----------------------------------------------------------------------
# Wi-Fi / time / TLS setup
# ----------------------------------------------------------------------
def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    wlan.connect(secrets.WIFI_SSID, secrets.WIFI_PASSWORD)
    for _ in range(30):
        if wlan.isconnected():
            print("Wi-Fi connected:", wlan.ifconfig())
            return
        time.sleep(1)
    raise RuntimeError("Wi-Fi connection failed")


def sync_time():
    # Required: TLS certificate validation checks notBefore/notAfter dates.
    # Without a correct clock, the TLS handshake fails even with valid certs.
    # Some networks (notably phone hotspots) block NTP's UDP/123 traffic --
    # try several public servers before giving up.
    ntp_servers = ["pool.ntp.org", "time.google.com", "time.cloudflare.com", "0.pool.ntp.org"]
    for host in ntp_servers:
        try:
            ntptime.host = host
            ntptime.settime()
            print("Time synced via", host, "-", time.localtime())
            return
        except Exception as e:
            print("NTP sync failed via", host, ":", e)
    raise RuntimeError(
        "NTP sync failed on all servers -- check the network allows UDP/123, "
        "or the hotspot is blocking it"
    )


def load_ca_cert():
    # DER bytes only -- MicroPython's PEM parsing is limited/unreliable on some ports.
    with open("ca.der", "rb") as f:
        return f.read()


def load_client_identity():
    # Mutual TLS (2026-11-20): the broker requires a client certificate signed by
    # the project CA. DER bytes, like ca.der. These two files live only on the
    # Pico and in hivemq/tls/clients/ on the laptop (gitignored) -- the key is secret.
    with open("client.der", "rb") as f:
        cert = f.read()
    with open("client.key.der", "rb") as f:
        key = f.read()
    return cert, key


def connect_mqtt(ca_cert, client_cert, client_key):
    client = MQTTClient(
        client_id=secrets.MQTT_CLIENT_ID,
        server=secrets.MQTT_HOST,
        port=secrets.MQTT_PORT,
        ssl=True,
        ssl_params={
            "cert_reqs": ssl.CERT_REQUIRED,
            "cadata": ca_cert,
            "cert": client_cert,   # client certificate (DER) -> broker checks it against the CA
            "key": client_key,     # matching private key (DER)
            "server_hostname": secrets.MQTT_HOST,  # required by newer mbedTLS builds
                                                    # when CERT_REQUIRED is set; must
                                                    # match an entry in server.crt's SAN
        },
    )
    client.connect()
    print("Connected to MQTT broker over mutual TLS")
    return client


# ----------------------------------------------------------------------
# Sampling + batched publish loop
# ----------------------------------------------------------------------
def publish_batch(client, topic, channel, t0_utc_ms, dt_ms, samples):
    payload = json.dumps({
        "device": secrets.MQTT_CLIENT_ID,
        "channel": channel,
        "t0_utc_ms": t0_utc_ms,
        "dt_ms": dt_ms,
        "samples": samples,
    })
    try:
        client.publish(topic, payload.encode())
    except Exception as e:
        # A single failed publish shouldn't crash the whole session -- print
        # and keep sampling. If failures persist, umqtt.simple will raise on
        # the next client.connect()/reconnect attempt, which is handled by
        # whatever process restarts main.py (left as a future improvement).
        print(channel, "publish failed:", e)


def main():
    connect_wifi()
    sync_time()
    anchor_clock()
    print("Epoch offset:", EPOCH_OFFSET_SECONDS, "s; UTC ms anchor:", _anchor_utc_ms)
    ca_cert = load_ca_cert()
    client_cert, client_key = load_client_identity()
    client = connect_mqtt(ca_cert, client_cert, client_key)

    # TLS handshake is RAM/CPU-heavy on MicroPython -- connect once at
    # startup, not per-message or per-reconnect-per-sample.

    ecg_adc = ADC(26)
    gsr_adc = ADC(27)

    ecg_batch = []
    gsr_batch = []

    now = time.ticks_ms()
    next_ecg_sample = now
    next_gsr_sample = now
    next_ecg_publish = time.ticks_add(now, ECG_BATCH_MS)
    next_gsr_publish = time.ticks_add(now, GSR_BATCH_MS)
    ecg_batch_t0_utc_ms = 0
    gsr_batch_t0_utc_ms = 0

    print("Starting ECG/GSR sampling loop...")
    while True:
        now = time.ticks_ms()

        # --- ECG sampling ---
        # Samples sit on a fixed schedule (next_* += interval), even if the
        # loop is briefly late, so t0 = scheduled time of the batch's first
        # sample makes t0 + i*dt exact for every sample in the batch.
        if time.ticks_diff(now, next_ecg_sample) >= 0:
            if not ecg_batch:
                ecg_batch_t0_utc_ms = utc_ms_at(next_ecg_sample)
            ecg_batch.append(ecg_adc.read_u16())  # raw 0-65535, no conversion here
            next_ecg_sample = time.ticks_add(next_ecg_sample, ECG_SAMPLE_INTERVAL_MS)

        # --- GSR sampling ---
        if time.ticks_diff(now, next_gsr_sample) >= 0:
            if not gsr_batch:
                gsr_batch_t0_utc_ms = utc_ms_at(next_gsr_sample)
            gsr_batch.append(gsr_adc.read_u16())
            next_gsr_sample = time.ticks_add(next_gsr_sample, GSR_SAMPLE_INTERVAL_MS)

        # --- ECG publish ---
        if time.ticks_diff(now, next_ecg_publish) >= 0 and ecg_batch:
            publish_batch(client, b"pico/ecg", "ecg", ecg_batch_t0_utc_ms,
                          ECG_SAMPLE_INTERVAL_MS, ecg_batch)
            ecg_batch = []
            next_ecg_publish = time.ticks_add(next_ecg_publish, ECG_BATCH_MS)

        # --- GSR publish ---
        if time.ticks_diff(now, next_gsr_publish) >= 0 and gsr_batch:
            publish_batch(client, b"pico/gsr", "gsr", gsr_batch_t0_utc_ms,
                          GSR_SAMPLE_INTERVAL_MS, gsr_batch)
            gsr_batch = []
            next_gsr_publish = time.ticks_add(next_gsr_publish, GSR_BATCH_MS)


if __name__ == "__main__":
    main()
