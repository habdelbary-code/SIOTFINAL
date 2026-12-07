"""Template for the Pico's secrets.py: copy to secrets.py, fill in the values, then copy it onto the Pico."""

# Wi-Fi network the Pico 2 W joins (2.4 GHz)
WIFI_SSID = "your-wifi-name"
WIFI_PASSWORD = "your-wifi-password"

# MQTT broker (HiveMQ in Docker on the laptop), mutual TLS
MQTT_HOST = "192.168.0.10"      # laptop's address; must match an entry in hivemq/tls/server.crt's SAN
MQTT_PORT = 8883                # MQTT over TLS
MQTT_CLIENT_ID = "pico01"       # unique per device
