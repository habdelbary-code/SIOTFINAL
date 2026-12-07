"""Start the live system: MQTT bridge, live predictor, dashboard and soft actuation, each in its own process.

Run: python -m app.main   -> http://127.0.0.1:8050
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time

from app import config

SERVICES = {
    "bridge": "app.acquisition.mqtt_bridge",
    "predictor": "app.processing.live_predictor",
    "dashboard": "app.dashboard.live_dashboard",
    "actuation": "app.actuation.soft_actuation",   # chime + dashboard alert
}


def main() -> None:
    procs = {name: subprocess.Popen([sys.executable, "-m", mod], cwd=config.REPO_ROOT)
             for name, mod in SERVICES.items()}
    print(f"Started {', '.join(procs)}. Dashboard: http://{config.DASH_HOST}:{config.DASH_PORT}  (Ctrl-C to stop)")
    stopping = False

    def shutdown(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        while not stopping:
            for name, p in procs.items():
                if p.poll() is not None:
                    print(f"!! {name} exited with code {p.returncode}; stopping the others")
                    stopping = True
            time.sleep(0.5)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for name, p in procs.items():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                print(f"!! {name} did not stop in 15 s; terminating")
                p.terminate()
        print("All services stopped.")


if __name__ == "__main__":
    main()
